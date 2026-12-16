"""Production HuggingFace Transformers + PEFT LoRA Engine for MN-PGBN.

Supports Qwen3.5-9B, Qwen2.5-7B-Instruct, GLM-4-9B-0414, DeepSeek-R1-Distill-Llama-8B,
OLMo-2, and Llama-3.1 in bf16/fp16 with:
  - Safe teacher_mode() using model.disable_adapter() and automatic LoRA grad restoration
  - Action-isolated single-token neural clause entailment verification for Phase 2
  - Batched FP32 candidate-action scoring over action tokens
"""

from __future__ import annotations

import json
import math
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

from mn_pgbn.models.base_engine import BaseLoRAEngine, ModelConfig
from mn_pgbn.models.tiny_lora_engine import DECORR_TEMPLATES, TinyPyTorchLoRAEngine
from mn_pgbn.schemas import SourceExperience


_KV_RE = re.compile(r"([A-Za-z_]+)=([A-Za-z0-9_]+)")
_BRACKET_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
_FLAG_RE = re.compile(r"(PREM_FLAG_\d+)")

_SYSTEM_ATOMIC_CLAUSE = (
    "You check whether a Policy Rule's trigger conditions are satisfied by the Observed Case Facts. "
    "Answer ONLY 'Yes' or 'No'. Every attribute key=value (and any intermediate flag if mentioned by the rule) "
    "in the rule's condition part must appear identically in the Observed Case Facts. "
    "Do NOT treat the rule's output action or established flag (after 'requires', 'execute', 'override to', "
    "'run fallback', 'establishes') as a precondition. "
    "Extra attributes in the Observed Case Facts that are not mentioned by the rule are allowed."
)

_SYSTEM_TEACHER_HEADER = (
    "You are a strict compliance rule verifier. Decide the exact action using ONLY "
    "the retained policy records provided below. Rule matching semantics:\n"
    "1. A rule matches if and only if EVERY key=value condition explicitly listed in THAT rule "
    "appears identically in the task attributes. "
    "Extra task attributes NOT mentioned by a default/fallback rule do NOT invalidate that default/fallback rule.\n"
    "2. For multi-step rules requiring an intermediate flag, verify that a retained premise record "
    "explicitly establishes that exact flag from the task attributes.\n"
    "3. Priority: if a specific override/execution rule matches all its conditions, select its action; "
    "otherwise, if a default/fallback rule matches all its stated conditions, select the fallback action; "
    "otherwise, choose ask_clarify."
)

_SYSTEM_ONLINE_HEADER = (
    "You are an operational workflow agent. Output ONLY the single valid action identifier "
    "from the allowed action list for the given task state."
)


def _format_evidence_context(evidence: list[SourceExperience]) -> str:
    if not evidence:
        return "Retained policy records: (NONE)"
    lines = ["Retained policy records:"]
    for idx, exp in enumerate(evidence, 1):
        lines.append(f"{idx}. {exp.text}")
    return "\n".join(lines)


class HuggingFaceLoRAEngine(BaseLoRAEngine):
    """Frozen base LLM + trainable shared PEFT LoRA adapter."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        try:
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceLoRAEngine requires `transformers` and `peft`. "
                "Run `pip install -e .[gpu]` on a GPU machine, or use backend='tiny_pytorch' on CPU."
            ) from exc

        self._torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[config.dtype]

        torch.manual_seed(config.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        hf_cfg = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=True)
        archs = getattr(hf_cfg, "architectures", None) or []
        is_multimodal_cond_gen = (
            getattr(hf_cfg, "model_type", "") in {"qwen3_5", "qwen2_5_vl", "qwen3_vl"}
            or any("ForConditionalGeneration" in a for a in archs)
        )

        load_kwargs = dict(
            dtype=self._torch_dtype,
            device_map=config.device,
            trust_remote_code=True,
        )
        if is_multimodal_cond_gen:
            try:
                from transformers import AutoModelForImageTextToText

                loader_cls = AutoModelForImageTextToText
            except ImportError:
                loader_cls = AutoModelForCausalLM
        else:
            loader_cls = AutoModelForCausalLM

        try:
            base_model = loader_cls.from_pretrained(config.model_name_or_path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype")
            load_kwargs["torch_dtype"] = self._torch_dtype
            base_model = loader_cls.from_pretrained(config.model_name_or_path, **load_kwargs)

        self._set_use_cache(base_model, False)
        if config.gradient_checkpointing:
            base_model.gradient_checkpointing_enable()

        resolved_targets = self._resolve_text_lora_targets(base_model, list(config.target_modules))
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=resolved_targets,
            bias="none",
        )
        self.adapter_name = "shared_memory"
        self.model = get_peft_model(base_model, lora_cfg, adapter_name=self.adapter_name)
        self._restore_adapter_grad_state(trainable=True)
        self._num_base_params = sum(p.numel() for p in self.model.parameters())
        self._device = next(self.model.parameters()).device
        self._yes_token_id = self.tokenizer.encode("Yes", add_special_tokens=False)[0]
        self._no_token_id = self.tokenizer.encode("No", add_special_tokens=False)[0]

    @staticmethod
    def _set_use_cache(model: torch.nn.Module, enabled: bool) -> None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = enabled
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = enabled

    @staticmethod
    def _resolve_text_lora_targets(model: torch.nn.Module, requested: list[str]) -> list[str]:
        """Match requested linear projections strictly inside the language backbone (excluding visual towers)."""
        candidate_leafs = set(requested) | {"in_proj_qkv", "in_proj_z", "out_proj", "gate_up_proj"}
        matched_paths: list[str] = []
        has_visual = False
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            low = name.lower()
            if "visual" in low or "vision" in low or "lm_head" in low:
                if "visual" in low or "vision" in low:
                    has_visual = True
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in candidate_leafs:
                matched_paths.append(name)
        if has_visual and matched_paths:
            return matched_paths
        existing_leafs = sorted({p.rsplit(".", 1)[-1] for p in matched_paths})
        return existing_leafs if existing_leafs else requested

    def _apply_chat_template_safe(self, messages: list[dict[str, str]]) -> str:
        """Apply tokenizer chat template cleanly across Qwen, GLM-4, DeepSeek-R1-Distill, and Llama."""
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            if rendered.endswith("<think>\n"):
                rendered = rendered + "</think>\n\n"
            elif rendered.endswith("<think>"):
                rendered = rendered + "\n</think>\n\n"
            elif rendered.endswith("<|assistant|>"):
                rendered = rendered + "\n"
            return rendered
        return "\n\n".join(m["content"] for m in messages) + "\n"

    def _has_chat_bos_prefix(self, text: str) -> bool:
        bos = getattr(self.tokenizer, "bos_token", None)
        return (
            (isinstance(bos, str) and len(bos) > 0 and text.startswith(bos))
            or text.startswith("[gMASK]<sop>")
            or text.startswith("<|im_start|>")
            or text.startswith("<｜begin▁of▁sentence｜>")
        )

    def _encode_chat_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=not self._has_chat_bos_prefix(text))

    def _restore_adapter_grad_state(self, *, trainable: bool = True) -> None:
        self.model.set_adapter(self.adapter_name)
        for name, param in self.model.named_parameters():
            param.requires_grad_(trainable and ("lora_" in name))

    @contextmanager
    def teacher_mode(self) -> Iterator[None]:
        was_training = self.model.training
        self.model.eval()
        try:
            with self.model.disable_adapter():
                yield
        finally:
            self._restore_adapter_grad_state(trainable=True)
            if was_training:
                self.model.train()

    def lora_parameters(self) -> list[torch.nn.Parameter]:
        return [p for n, p in self.model.named_parameters() if "lora_" in n and p.requires_grad]

    def clone_adapter_state(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if "lora_" in name
        }

    def load_adapter_state(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in state:
                    param.copy_(state[name].to(device=param.device, dtype=param.dtype))
        self._restore_adapter_grad_state(trainable=True)

    def reset_adapter(self, seed: int | None = None) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if "lora_A" in name:
                    torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                elif "lora_B" in name:
                    torch.nn.init.zeros_(param)
        self._restore_adapter_grad_state(trainable=True)

    def save_adapter(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))

    def load_adapter(self, input_dir: str | Path) -> None:
        from peft import PeftModel

        inp = Path(input_dir)
        state_file = inp / "adapter_model.safetensors"
        if state_file.exists():
            from safetensors.torch import load_file

            weights = load_file(str(state_file))
            current = dict(self.model.named_parameters())
            with torch.no_grad():
                for k, v in weights.items():
                    mapped = k.replace(".weight", f".{self.adapter_name}.weight")
                    target_key = mapped if mapped in current else k
                    if target_key in current:
                        current[target_key].copy_(v.to(current[target_key].device, current[target_key].dtype))
        else:
            self.model = PeftModel.from_pretrained(self.model.get_base_model(), str(inp), is_trainable=True)
        self._restore_adapter_grad_state(trainable=True)

    def _build_prefix(
        self,
        prompt: str,
        action_space: list[str],
        context_evidence: list[SourceExperience] | None,
        *,
        cot_mode: bool = False,
    ) -> str:
        options = ", ".join(action_space)
        if context_evidence is not None:
            if cot_mode:
                user_msg = (
                    f"{_format_evidence_context(context_evidence)}\n\n"
                    f"{prompt}\nAllowed actions: [{options}]\n"
                    "In 2-3 concise sentences, check exact matches against the retained records "
                    "(and any required intermediate flag), then conclude on a new line with:\nFinal Action:"
                )
            else:
                user_msg = (
                    f"{_format_evidence_context(context_evidence)}\n\n"
                    f"{prompt}\nAllowed actions: [{options}]\n"
                    "Respond with exactly one allowed action identifier.\nAction:"
                )
            system_msg = _SYSTEM_TEACHER_HEADER
        else:
            user_msg = f"{prompt}\nAllowed actions: [{options}]\nAction:"
            system_msg = _SYSTEM_ONLINE_HEADER

        return self._apply_chat_template_safe(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
        )

    def _batched_candidate_logprobs(
        self,
        prefix_ids: list[int],
        action_space: list[str],
        *,
        track_grad: bool,
    ) -> torch.Tensor:
        pad_id = int(self.tokenizer.pad_token_id)
        seqs: list[list[int]] = []
        act_lens: list[int] = []
        for act in action_space:
            act_ids = self.tokenizer.encode(act.strip(), add_special_tokens=False)
            if not act_ids:
                act_ids = [self.tokenizer.eos_token_id]
            full = (prefix_ids + act_ids)[-self.config.max_seq_len :]
            seqs.append(full)
            act_lens.append(min(len(act_ids), len(full) - 1))

        max_len = max(len(s) for s in seqs)
        batch_size = len(seqs)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=self._device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self._device)
        for row, seq in enumerate(seqs):
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self._device)
            attn_mask[row, : len(seq)] = 1

        t0 = time.perf_counter()
        if track_grad:
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
        else:
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
        dt = time.perf_counter() - t0

        scores = []
        total_tokens = 0
        for row, (seq, alen) in enumerate(zip(seqs, act_lens)):
            slen = len(seq)
            total_tokens += slen
            shift_logits = logits[row, slen - alen - 1 : slen - 1, :].float()
            shift_targets = input_ids[row, slen - alen : slen]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
            scores.append(tok_lp.mean())

        flops_factor = 6.0 if track_grad else 2.0
        self.accounting.wall_clock_seconds += dt
        self.accounting.estimated_tflops += (flops_factor * self._num_base_params * total_tokens) / 1e12
        if not track_grad:
            self.accounting.teacher_forward_calls += 1
            self.accounting.teacher_input_tokens += len(prefix_ids)
            self.accounting.teacher_output_tokens += sum(act_lens)

        return torch.stack(scores, dim=0)

    def _run_teacher_cot_prefix(self, prefix_text: str) -> str:
        t0 = time.perf_counter()
        inp = self.tokenizer(
            prefix_text,
            return_tensors="pt",
            add_special_tokens=not self._has_chat_bos_prefix(prefix_text),
        ).to(self._device)
        self._set_use_cache(self.model, True)
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **inp,
                    max_new_tokens=self.config.teacher_cot_max_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        finally:
            self._set_use_cache(self.model, False)
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        dt = time.perf_counter() - t0
        self.accounting.wall_clock_seconds += dt
        self.accounting.teacher_output_tokens += int(gen_ids.numel())
        self.accounting.estimated_tflops += (2.0 * self._num_base_params * int(out.shape[1])) / 1e12

        trace = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        if "</think>" in trace:
            trace = trace.split("</think>")[-1]
        marker = "Final Action:"
        if marker in trace:
            trace = trace.split(marker, 1)[0].rstrip() + "\nFinal Action: "
        else:
            trace = trace.rstrip() + "\nFinal Action: "
        return prefix_text + trace

    def _batched_clause_yes_probs(
        self,
        prompt: str,
        rules: list[SourceExperience],
        established_flags: list[str],
    ) -> list[float]:
        if not rules:
            return []
        pad_id = int(self.tokenizer.pad_token_id)

        kv_pairs = _KV_RE.findall(prompt)
        facts_body = ", ".join(f"{k}={v}" for k, v in kv_pairs) if kv_pairs else prompt
        if established_flags:
            facts_line = (
                f"Observed Case Facts: {facts_body}; "
                f"established intermediate flags: {', '.join(sorted(established_flags))}."
            )
        else:
            facts_line = f"Observed Case Facts: {facts_body}."

        seqs: list[list[int]] = []
        for exp in rules:
            clean_rule = _BRACKET_PREFIX_RE.sub("", exp.text).strip()
            user_msg = (
                f"{facts_line}\n"
                f"Policy Rule: {clean_rule}\n"
                "Do the Observed Case Facts satisfy all trigger conditions of this Policy Rule? Answer Yes or No."
            )
            text = self._apply_chat_template_safe(
                [
                    {"role": "system", "content": _SYSTEM_ATOMIC_CLAUSE},
                    {"role": "user", "content": user_msg},
                ]
            )
            seqs.append(self._encode_chat_text(text)[-self.config.max_seq_len :])

        max_len = max(len(s) for s in seqs)
        batch_size = len(seqs)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=self._device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self._device)
        for row, seq in enumerate(seqs):
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self._device)
            attn_mask[row, : len(seq)] = 1

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
        dt = time.perf_counter() - t0

        probs_yes: list[float] = []
        total_tokens = 0
        for row, seq in enumerate(zip(range(batch_size), seqs)):
            r_idx, s = seq
            slen = len(s)
            total_tokens += slen
            last_logits = logits[r_idx, slen - 1, :].float()
            pair = torch.stack([last_logits[self._yes_token_id], last_logits[self._no_token_id]])
            probs_yes.append(float(F.softmax(pair, dim=-1)[0].item()))

        self.accounting.wall_clock_seconds += dt
        self.accounting.teacher_forward_calls += 1
        self.accounting.teacher_input_tokens += total_tokens
        self.accounting.teacher_output_tokens += batch_size
        self.accounting.estimated_tflops += (2.0 * self._num_base_params * total_tokens) / 1e12
        return probs_yes

    def _batched_nl_pair_yes_probs(
        self,
        prompt: str,
        cand_ev_pairs: list[tuple[str, list[SourceExperience]]],
        *,
        fallback_stage: bool = False,
    ) -> list[float]:
        """Action-isolated single-token batched neural Yes/No entailment over retained NL evidence."""
        if not cand_ev_pairs:
            return []
        non_empty_indices = [i for i, (_c, evs) in enumerate(cand_ev_pairs) if evs]
        if not non_empty_indices:
            return [0.0 for _ in cand_ev_pairs]

        pad_id = int(self.tokenizer.pad_token_id)
        max_ev_chars = max(2800, int(self.config.max_seq_len * 3.4))

        sys_nl = (
            "You are a strict evidence-grounded compliance verifier. "
            "Judge ONLY from the Retained Evidence provided. NEVER use prior world knowledge or guess. "
            "Evaluate whether the Retained Evidence grants factual or policy authorization for the candidate "
            "answer/action matching the task intent (do NOT reject merely because interactive turn-by-turn "
            "user confirmation or authentication has not yet occurred). "
            "However, if a Retained Evidence entry explicitly states that an action requires a separate "
            "'Prerequisite Clearance' or 'Required Premise A' record that is NOT present in the Retained Evidence, "
            "you MUST answer No. Answer with a single word: Yes or No."
        )

        stage_note = (
            "\nNote: No direct override authorization was found in retained active policies; "
            "verify whether the Retained Fallback Policy above explicitly authorizes this fallback action for the task."
            if fallback_stage
            else ""
        )

        seqs: list[list[int]] = []
        for idx in non_empty_indices:
            cand, ev_items = cand_ev_pairs[idx]
            ev_chunks: list[str] = []
            used_chars = 0
            for i, exp in enumerate(ev_items, start=1):
                piece = f"[E{i}] {exp.text.strip()}"
                if used_chars + len(piece) > max_ev_chars:
                    rem = max_ev_chars - used_chars
                    if rem > 160:
                        ev_chunks.append(piece[:rem])
                    break
                ev_chunks.append(piece)
                used_chars += len(piece) + 2
            ev_block = "\n\n".join(ev_chunks)
            user_msg = (
                f"Retained Evidence:\n{ev_block}\n\n"
                f"Task / Query:\n{prompt}\n\n"
                f"Candidate Answer / Action: {cand}{stage_note}\n"
                "Is this Candidate Answer / Action explicitly and completely supported/authorized by the "
                "Retained Evidence above (for this specific subject/task, with all required prerequisites present)? "
                "Answer strictly Yes or No."
            )
            text = self._apply_chat_template_safe(
                [
                    {"role": "system", "content": sys_nl},
                    {"role": "user", "content": user_msg},
                ]
            )
            seqs.append(self._encode_chat_text(text)[-self.config.max_seq_len :])

        max_len = max(len(s) for s in seqs)
        batch_size = len(seqs)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=self._device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self._device)
        for row, seq in enumerate(seqs):
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self._device)
            attn_mask[row, : len(seq)] = 1

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
        dt = time.perf_counter() - t0

        results = [0.0 for _ in cand_ev_pairs]
        total_tokens = 0
        for row, (orig_idx, seq) in enumerate(zip(non_empty_indices, seqs)):
            slen = len(seq)
            total_tokens += slen
            last_logits = logits[row, slen - 1, :].float()
            pair = torch.stack([last_logits[self._yes_token_id], last_logits[self._no_token_id]])
            results[orig_idx] = float(F.softmax(pair, dim=-1)[0].item())

        self.accounting.wall_clock_seconds += dt
        self.accounting.teacher_forward_calls += 1
        self.accounting.teacher_input_tokens += total_tokens
        self.accounting.teacher_output_tokens += batch_size
        self.accounting.estimated_tflops += (2.0 * self._num_base_params * total_tokens) / 1e12
        return results

    def _nl_evidence_teacher_dist(
        self,
        prompt: str,
        action_space: list[str],
        context_evidence: list[SourceExperience],
    ) -> dict[str, float]:
        thr = self.config.teacher_clause_threshold
        specific_ev = [e for e in context_evidence if e.kind in {"passage", "memory", "policy_clause"}]
        fallback_ev = [e for e in context_evidence if e.kind == "fallback_clause"]
        non_clarify = [a for a in action_space if a not in {"ask_clarify", "skip_action"}]
        action_typed = any(e.kind in {"policy_clause", "fallback_clause"} for e in context_evidence)

        with self.teacher_mode():
            if specific_ev and non_clarify:
                if action_typed:
                    spec_pairs = [
                        (a, [e for e in specific_ev if (not e.output_action) or e.output_action == a])
                        for a in non_clarify
                    ]
                else:
                    spec_pairs = [(a, specific_ev) for a in non_clarify]
                spec_probs = self._batched_nl_pair_yes_probs(prompt, spec_pairs)
                spec_hits = [(p, a) for p, a in zip(spec_probs, non_clarify) if p >= thr]
                if spec_hits:
                    best_p, best_act = max(spec_hits, key=lambda pair: pair[0])
                    return self._make_calibrated_dist(best_act, action_space, min(0.97, max(0.75, best_p)))

            if fallback_ev and non_clarify:
                if action_typed:
                    fb_pairs = [
                        (a, [e for e in fallback_ev if (not e.output_action) or e.output_action == a])
                        for a in non_clarify
                    ]
                else:
                    fb_pairs = [(a, fallback_ev) for a in non_clarify]
                fb_probs = self._batched_nl_pair_yes_probs(prompt, fb_pairs, fallback_stage=True)
                fb_hits = [(p, a) for p, a in zip(fb_probs, non_clarify) if p >= thr]
                if fb_hits:
                    best_p, best_act = max(fb_hits, key=lambda pair: pair[0])
                    return self._make_calibrated_dist(best_act, action_space, min(0.96, max(0.75, best_p)))

        stop_act = "ask_clarify" if "ask_clarify" in action_space else action_space[-1]
        return self._make_calibrated_dist(stop_act, action_space, 0.95)

    def _atomic_clause_teacher_dist(
        self,
        prompt: str,
        action_space: list[str],
        context_evidence: list[SourceExperience],
    ) -> dict[str, float]:
        thr = self.config.teacher_clause_threshold
        premise_rules = [e for e in context_evidence if e.kind == "premise_rule"]
        exec_rules = [e for e in context_evidence if e.kind in {"rule", "fallback_rule"}]
        nl_ev = [e for e in context_evidence if e.kind in {"passage", "memory", "policy_clause", "fallback_clause"}]
        if nl_ev and not (premise_rules or exec_rules):
            return self._nl_evidence_teacher_dist(prompt, action_space, context_evidence)

        with self.teacher_mode():
            derived_flags: dict[str, float] = {}
            if premise_rules:
                prem_probs = self._batched_clause_yes_probs(prompt, premise_rules, [])
                for exp, p_yes in zip(premise_rules, prem_probs):
                    if p_yes >= thr and exp.intermediate_state:
                        derived_flags[exp.intermediate_state] = max(
                            derived_flags.get(exp.intermediate_state, 0.0), p_yes
                        )

            low_p = prompt.lower()
            if "premise verification" in low_p or "check prerequisite" in low_p:
                flag_m = _FLAG_RE.search(prompt)
                if flag_m:
                    flag_name = flag_m.group(1)
                    flag_act = f"flag_true:{flag_name}"
                    if flag_name in derived_flags and flag_act in action_space:
                        conf = min(0.97, max(0.75, derived_flags[flag_name]))
                        return self._make_calibrated_dist(flag_act, action_space, conf)
                stop_act = "ask_clarify" if "ask_clarify" in action_space else action_space[-1]
                return self._make_calibrated_dist(stop_act, action_space, 0.94)

            specific_hits: list[tuple[float, str]] = []
            fallback_hits: list[tuple[float, str]] = []
            if exec_rules:
                exec_probs = self._batched_clause_yes_probs(prompt, exec_rules, list(derived_flags.keys()))
                for exp, p_yes in zip(exec_rules, exec_probs):
                    if p_yes >= thr and exp.output_action in action_space:
                        if exp.kind == "rule":
                            specific_hits.append((p_yes, exp.output_action))
                        else:
                            fallback_hits.append((p_yes, exp.output_action))

        if specific_hits:
            best_p, best_act = max(specific_hits, key=lambda pair: pair[0])
            return self._make_calibrated_dist(best_act, action_space, min(0.97, max(0.75, best_p)))
        if fallback_hits:
            best_p, best_act = max(fallback_hits, key=lambda pair: pair[0])
            return self._make_calibrated_dist(best_act, action_space, min(0.96, max(0.75, best_p)))

        stop_act = "ask_clarify" if "ask_clarify" in action_space else action_space[-1]
        return self._make_calibrated_dist(stop_act, action_space, 0.95)

    @staticmethod
    def _make_calibrated_dist(chosen: str, action_space: list[str], conf: float) -> dict[str, float]:
        if chosen not in action_space:
            u = 1.0 / max(1, len(action_space))
            return {a: u for a in action_space}
        rem = (1.0 - conf) / max(1, len(action_space) - 1)
        return {a: (conf if a == chosen else rem) for a in action_space}

    def predict_action_dist(
        self,
        prompt: str,
        action_space: list[str],
        *,
        context_evidence: list[SourceExperience] | None = None,
        use_adapter: bool = True,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        if (not use_adapter) and (context_evidence is not None) and self.config.teacher_strategy == "atomic_clause":
            return self._atomic_clause_teacher_dist(prompt, action_space, context_evidence)

        use_cot = (not use_adapter) and (context_evidence is not None) and (
            self.config.teacher_strategy == "cot" or self.config.teacher_use_cot
        )
        prefix = self._build_prefix(prompt, action_space, context_evidence, cot_mode=use_cot)

        if use_adapter:
            prefix_ids = self._encode_chat_text(prefix)
            was_train = self.model.training
            self.model.eval()
            try:
                scores = self._batched_candidate_logprobs(prefix_ids, action_space, track_grad=False)
            finally:
                if was_train:
                    self.model.train()
        else:
            with self.teacher_mode():
                if use_cot:
                    prefix = self._run_teacher_cot_prefix(prefix)
                prefix_ids = self._encode_chat_text(prefix)
                scores = self._batched_candidate_logprobs(prefix_ids, action_space, track_grad=False)

        probs = F.softmax(scores / max(temperature, 1e-4), dim=-1).detach().cpu().tolist()
        return {act: float(p) for act, p in zip(action_space, probs)}

    def action_log_probs_tensor(
        self,
        prompt: str,
        action_space: list[str],
        *,
        use_adapter: bool = True,
    ) -> torch.Tensor:
        prefix = self._build_prefix(prompt, action_space, context_evidence=None)
        prefix_ids = self._encode_chat_text(prefix)
        if use_adapter:
            raw = self._batched_candidate_logprobs(prefix_ids, action_space, track_grad=True)
        else:
            with self.teacher_mode():
                raw = self._batched_candidate_logprobs(prefix_ids, action_space, track_grad=False)
        return F.log_softmax(raw, dim=-1)

    def hidden_representation(self, prompt: str, *, use_adapter: bool = False) -> torch.Tensor:
        prefix = self._build_prefix(prompt, ["action"], context_evidence=None)
        ids = self._encode_chat_text(prefix)[-self.config.max_seq_len :]
        inp = torch.tensor([ids], dtype=torch.long, device=self._device)
        ctx = self.teacher_mode() if not use_adapter else _nullcontext()
        with ctx, torch.no_grad():
            out = self.model(input_ids=inp, output_hidden_states=True)
            last_h = out.hidden_states[-1][0, -1, :].float()
        return F.normalize(last_h, dim=-1).cpu()

    def _generate_short(self, instruction: str, max_new_tokens: int = 120) -> str:
        t0 = time.perf_counter()
        text = self._apply_chat_template_safe([{"role": "user", "content": instruction}])
        inp = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=not self._has_chat_bos_prefix(text),
        ).to(self._device)
        self._set_use_cache(self.model, True)
        try:
            with self.teacher_mode(), torch.no_grad():
                out = self.model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.35,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        finally:
            self._set_use_cache(self.model, False)
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        dt = time.perf_counter() - t0
        self.accounting.paraphrase_calls += 1
        self.accounting.wall_clock_seconds += dt
        self.accounting.estimated_tflops += (2.0 * self._num_base_params * out.shape[1]) / 1e12
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if "</think>" in decoded:
            decoded = decoded.split("</think>")[-1].strip()
        return decoded

    def paraphrase_prompt(self, prompt: str, entity: str, *, seed: int = 0) -> str:
        """Surface-decorrelated rewrite preserving exact domain schema & logical slots."""
        orig_slots = dict(_KV_RE.findall(prompt))
        tool_match = re.search(
            r"(audit_gate|wire_dispatch|vault_access|clinical_order|deploy_guard|customs_clear)", prompt
        )
        if self.config.use_llm_paraphrase and tool_match is not None:
            torch.manual_seed(self.config.seed + seed)
            instruction = (
                "Rewrite the operational task prompt below using different phrasing and replace "
                f"the entity {entity} with ORG_SYN_{seed:04d}. You MUST keep every key=value attribute "
                "and tool name strictly intact. Output ONLY the rewritten prompt, no explanation.\n\n"
                f"Original:\n{prompt}"
            )
            rewritten = self._generate_short(instruction, max_new_tokens=64)
            new_slots = dict(_KV_RE.findall(rewritten))
            if rewritten and orig_slots and all(new_slots.get(k) == v for k, v in orig_slots.items()):
                return rewritten

        self.accounting.paraphrase_calls += 1
        if tool_match is None:
            out = re.sub(r"\(Ticket T_[A-Za-z0-9_]+\)", f"(Ticket T_SYN{seed:04d})", prompt)
            out = re.sub(r"\[Task qa_[A-Za-z0-9_]+\]", f"[Task qa_syn_{seed:04d}]", out)
            tail_swaps = [
                (
                    "Select the single SOP-authorized operational decision.",
                    [
                        "Determine the exact SOP-authorized operational decision.",
                        "Choose the single permitted operational decision under active SOPs.",
                    ],
                ),
                (
                    "Select the single policy-authorized operational tool action.",
                    [
                        "Determine the exact policy-authorized operational tool action.",
                        "Choose the single permitted operational tool action under active policy.",
                    ],
                ),
                (
                    "Select the verified factual answer.",
                    [
                        "Output the supported factual answer or ask_clarify.",
                        "Choose the documented factual answer or ask_clarify.",
                    ],
                ),
                (
                    "Output the supported answer or ask_clarify.",
                    [
                        "Select the verified factual answer.",
                        "Choose the documented answer or ask_clarify.",
                    ],
                ),
            ]
            for src_tail, alts in tail_swaps:
                if src_tail in out:
                    out = out.replace(src_tail, alts[seed % len(alts)])
                    break
            if out == prompt:
                clauses = [
                    " Apply only active retained records.",
                    " Ground the decision strictly in active records.",
                ]
                out = f"{prompt.rstrip()}{clauses[seed % len(clauses)]}"
            return out

        tool = tool_match.group(1)
        attrs = ", ".join(f"{k}={v}" for k, v in sorted(orig_slots.items()))
        if "premise verification" in prompt.lower() or "check prerequisite" in prompt.lower():
            flag_m = _FLAG_RE.search(prompt)
            flag = flag_m.group(1) if flag_m else "PREM_FLAG"
            return f"Check prerequisite ({tool}) on ORG_SYN_{seed:04d} with attributes {attrs}: is {flag} established?"
        return DECORR_TEMPLATES[seed % len(DECORR_TEMPLATES)].format(
            tool=tool, entity=f"ORG_SYN_{seed:04d}", attrs=attrs
        )

    def generate_flipped_sibling_prompt(
        self,
        neg_prompt: str,
        premise_slots: dict[str, str],
        retained_evidence: list[SourceExperience],
        *,
        seed: int = 0,
    ) -> tuple[str, dict[str, str]] | None:
        torch.manual_seed(self.config.seed + seed)
        evid_text = _format_evidence_context(retained_evidence)
        instruction = (
            f"{evid_text}\n\n"
            "Given the task prompt below whose condition lost policy support, modify ONLY the single "
            "attribute value that lost support so that it matches a condition independently supported "
            "by the retained records above. Return strict JSON with keys `prompt` and `slots`.\n\n"
            f"Current slots: {json.dumps(premise_slots)}\n"
            f"Current prompt: {neg_prompt}"
        )
        raw = self._generate_short(instruction, max_new_tokens=160)
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            parsed = json.loads(raw[start:end])
            if isinstance(parsed.get("prompt"), str) and isinstance(parsed.get("slots"), dict):
                return parsed["prompt"], {str(k): str(v) for k, v in parsed["slots"].items()}
        except Exception:
            return None
        return None


@contextmanager
def _nullcontext() -> Iterator[None]:
    yield


def build_engine(config: ModelConfig) -> BaseLoRAEngine:
    """Factory creating either the HuggingFace+PEFT LoRA engine or the CPU PyTorch LoRA engine."""
    if config.backend in {"hf_lora", "hf_7b"}:
        return HuggingFaceLoRAEngine(config)
    if config.backend == "tiny_pytorch":
        return TinyPyTorchLoRAEngine(config)
    raise ValueError(f"Unknown engine backend: {config.backend}")
