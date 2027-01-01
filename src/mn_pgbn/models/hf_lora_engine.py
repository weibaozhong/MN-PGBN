"""Production 7B HuggingFace Transformers + PEFT LoRA engine.

Supports Qwen3.5-9B/4B, GLM-4-9B-0414, DeepSeek-R1-Distill-Llama-8B, and Phi-4-mini-instruct in bf16.
Adopts Cortex's verified engineering idioms:
  - Safe _teacher_mode() using model.disable_adapter() with explicit requires_grad restoration
  - Batched candidate-action scoring in FP32 over action tokens only (no full-vocab FP32 blowup)
  - Strict FLOPs and wall-clock compute accounting
"""

from __future__ import annotations

import json
import math
import os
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
_SYSTEM_ATOMIC_CLAUSE = (
    "You check whether a Policy Rule's trigger conditions are satisfied by the Observed Case Facts. "
    "Answer ONLY 'Yes' or 'No'. Every attribute key=value (and any intermediate flag if mentioned by the rule) "
    "in the rule's condition part must appear identically in the Observed Case Facts. "
    "Do NOT treat the rule's output action or established flag (after 'requires', 'execute', 'override to', 'run fallback', 'establishes') as a precondition. "
    "Extra attributes in the Observed Case Facts that are not mentioned by the rule are allowed."
)

_BRACKET_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")

_FLAG_RE = re.compile(r"(PREM_FLAG_\d+)")

_SYSTEM_TEACHER_HEADER = (
    "You are a strict compliance rule verifier. Decide the exact action using ONLY "
    "the retained policy records provided below. Rule matching semantics:\n"
    "1. A rule matches if and only if EVERY key=value condition explicitly listed in THAT rule "
    "appears identically in the task attributes (e.g., alpha_f7 does NOT match beta_f7). "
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
    """7B bf16 frozen base model + trainable shared PEFT LoRA adapter."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        try:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceLoRAEngine requires `transformers` and `peft`. "
                "Install requirements.txt on your GPU server, or use backend='tiny_pytorch' locally."
            ) from exc

        self._torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[config.dtype]

        torch.manual_seed(config.seed)
        self.tokenizer = self._load_tokenizer_safe(config.model_name_or_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        hf_cfg = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=True)
        archs = getattr(hf_cfg, "architectures", None) or []
        model_type = getattr(hf_cfg, "model_type", "")
        is_multimodal_cond_gen = (
            model_type in {"qwen3_5", "qwen2_5_vl", "qwen3_vl"}
            or any("ForConditionalGeneration" in a for a in archs)
        )
        # Phi-4-mini-instruct ships a legacy transformers-4.x modeling_phi3.py in auto_map;
        # use transformers 5.x native Phi3ForCausalLM instead.
        use_remote_code = model_type != "phi3"

        load_kwargs = dict(
            dtype=self._torch_dtype,
            device_map=config.device,
            trust_remote_code=use_remote_code,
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
        auto_gc = False
        if torch.cuda.is_available() and os.environ.get("MNPGBN_AUTO_GRAD_CKPT", "1") == "1":
            try:
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if total_vram_gb < 58.0:
                    auto_gc = True
            except Exception:
                pass
        self._auto_grad_ckpt = bool(auto_gc)
        if config.gradient_checkpointing or self._auto_grad_ckpt:
            try:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                base_model.gradient_checkpointing_enable()
            try:
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()
            except Exception:
                pass
            print(
                f"[Engine] Gradient checkpointing enabled (config={config.gradient_checkpointing}, auto_gc={self._auto_grad_ckpt})",
                flush=True,
            )

        # Select matching text-backbone linear modules (exclude vision encoder towers on Qwen3.5!)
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
        yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)
        no_ids = self.tokenizer.encode("No", add_special_tokens=False)
        self._yes_token_id = yes_ids[0]
        self._no_token_id = no_ids[0]
        self._yes_token_ids = sorted(
            {
                self.tokenizer.encode(w, add_special_tokens=False)[0]
                for w in ("Yes", " Yes", "yes", " yes")
                if len(self.tokenizer.encode(w, add_special_tokens=False)) == 1
            }
            | {self._yes_token_id}
        )
        self._no_token_ids = sorted(
            {
                self.tokenizer.encode(w, add_special_tokens=False)[0]
                for w in ("No", " No", "no", " no")
                if len(self.tokenizer.encode(w, add_special_tokens=False)) == 1
            }
            | {self._no_token_id}
        )

    @staticmethod
    def _load_tokenizer_safe(model_name_or_path: str):
        """Guard against transformers 5.x LlamaTokenizer overwriting ByteLevel BPE (DeepSeek-R1-Distill-Llama-8B)."""
        from transformers import AutoTokenizer, PreTrainedTokenizerFast

        tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        probe = "Hello world\nBRIEF: ok"
        try:
            roundtrip = tok.decode(tok.encode(probe, add_special_tokens=False), skip_special_tokens=True)
        except Exception:
            roundtrip = ""
        if roundtrip == probe:
            return tok

        model_dir = Path(model_name_or_path)
        tjson = model_dir / "tokenizer.json"
        tcfg = model_dir / "tokenizer_config.json"
        if tjson.exists():
            cfg = json.loads(tcfg.read_text(encoding="utf-8")) if tcfg.exists() else {}

            def _tok_str(val):
                return val.get("content") if isinstance(val, dict) else val

            bos = _tok_str(cfg.get("bos_token"))
            eos = _tok_str(cfg.get("eos_token"))
            pad = _tok_str(cfg.get("pad_token")) or eos
            fixed = PreTrainedTokenizerFast(
                tokenizer_file=str(tjson),
                bos_token=bos,
                eos_token=eos,
                pad_token=pad,
                chat_template=cfg.get("chat_template"),
            )
            rt2 = fixed.decode(fixed.encode(probe, add_special_tokens=False), skip_special_tokens=True)
            if rt2 == probe:
                print(
                    f"[Engine] Applied PreTrainedTokenizerFast fallback for {model_name_or_path} "
                    "(fixed transformers 5.x SentencePiece overwrite on ByteLevel BPE)",
                    flush=True,
                )
                return fixed
        return tok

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
        # Include hybrid linear-attn projs (Qwen3.5) and fused projections (GLM-4 gate_up_proj, Phi-4-mini qkv_proj)
        candidate_leafs = set(requested) | {"in_proj_qkv", "in_proj_z", "out_proj", "gate_up_proj", "qkv_proj"}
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
            # Explicit full module paths guarantee zero LoRA attachment to vision encoder
            return matched_paths
        # Pure text model: return leaf names that actually exist
        existing_leafs = sorted({p.rsplit(".", 1)[-1] for p in matched_paths})
        return existing_leafs if existing_leafs else requested

    def _apply_chat_template_safe(self, messages: list[dict[str, str]]) -> str:
        """Apply tokenizer chat template cleanly across Qwen3.5, GLM-4, and DeepSeek-R1-Distill."""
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
            # DeepSeek-R1-Distill / Z1 templates append `<think>\n`: close empty thought block
            # so single-token Yes/No probes, candidate action scoring, and short gens land at answer slot.
            if rendered.endswith("<think>\n"):
                rendered = rendered + "</think>\n\n"
            elif rendered.endswith("<think>"):
                rendered = rendered + "\n</think>\n\n"
            # GLM-4-9B-0414 ends generation prompt at `<|assistant|>` without newline whereas all
            # assistant turns follow `<|assistant|>\n{content}`.
            elif rendered.endswith("<|assistant|>"):
                rendered = rendered + "\n"
            return rendered
        return "\n\n".join(m["content"] for m in messages) + "\n"

    def _encode_chat_text(self, text: str) -> list[int]:
        """Encode already chat-templated text without prepending duplicate BOS/[gMASK]<sop> tokens."""
        bos = getattr(self.tokenizer, "bos_token", None)
        already_prefixed = (
            (isinstance(bos, str) and len(bos) > 0 and text.startswith(bos))
            or text.startswith("[gMASK]<sop>")
            or text.startswith("<|im_start|>")
            or text.startswith("<｜begin▁of▁sentence｜>")
        )
        return self.tokenizer.encode(text, add_special_tokens=not already_prefixed)

    def _restore_adapter_grad_state(self, *, trainable: bool = True) -> None:
        """Guard against PEFT pitfall (observed in Cortex method.py#L218) where disable_adapter resets grads."""
        self.model.set_adapter(self.adapter_name)
        for name, param in self.model.named_parameters():
            is_lora = "lora_" in name
            param.requires_grad_(trainable and is_lora)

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
                    "In 2-3 concise sentences, check exact key=value matches against the retained records "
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
        """Score all candidate actions in a single padded GPU forward pass (4x faster on 7B)."""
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
        use_ckpt = bool(self.config.gradient_checkpointing or getattr(self, "_auto_grad_ckpt", False))
        turbo_lm = os.environ.get("MNPGBN_FAST_BATCH", "0") == "1"
        base_model = self.model.get_base_model() if turbo_lm else None
        lm_head = (
            base_model.get_output_embeddings()
            if (base_model is not None and hasattr(base_model, "model") and hasattr(base_model, "get_output_embeddings"))
            else None
        )
        use_action_only = bool(turbo_lm and base_model is not None and hasattr(base_model, "model") and lm_head is not None)

        if track_grad:
            if use_ckpt and not self.model.training:
                self.model.train()
            if use_action_only:
                h_out = base_model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
            else:
                logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
        else:
            was_tr = self.model.training
            self.model.eval()
            try:
                with torch.no_grad():
                    if use_action_only:
                        h_out = base_model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
                    else:
                        logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            finally:
                if was_tr:
                    self.model.train()
        dt = time.perf_counter() - t0

        scores = []
        total_tokens = sum(len(s) for s in seqs)
        if use_action_only:
            row_idx: list[int] = []
            pos_idx: list[int] = []
            tgt_ids: list[int] = []
            splits: list[int] = []
            for row, (seq, alen) in enumerate(zip(seqs, act_lens)):
                slen = len(seq)
                for k in range(alen):
                    row_idx.append(row)
                    pos_idx.append(slen - alen - 1 + k)
                    tgt_ids.append(seq[slen - alen + k])
                splits.append(alen)
            r_t = torch.tensor(row_idx, dtype=torch.long, device=self._device)
            p_t = torch.tensor(pos_idx, dtype=torch.long, device=self._device)
            t_t = torch.tensor(tgt_ids, dtype=torch.long, device=self._device)
            act_logits = lm_head(h_out[r_t, p_t, :]).float()
            tok_lp = F.log_softmax(act_logits, dim=-1).gather(-1, t_t.unsqueeze(-1)).squeeze(-1)
            scores = [chunk.mean() for chunk in torch.split(tok_lp, splits)]
            del h_out, act_logits
        else:
            for row, (seq, alen) in enumerate(zip(seqs, act_lens)):
                slen = len(seq)
                # FP32 slice over action tokens only (Cortex training.py pattern)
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

    def _iter_batched_multi_items_logprobs(
        self,
        encoded_items: list[tuple[list[int], list[str]]],
        *,
        track_grad: bool,
        max_batch_seqs: int = 32,
        max_padded_tokens: int = 11000,
    ) -> Iterator[tuple[list[int], list[torch.Tensor]]]:
        """Stream packed right-padded GPU chunks one at a time so two autograd graphs never coexist in VRAM."""
        if not encoded_items:
            return
        pad_id = int(self.tokenizer.pad_token_id)

        item_seqs: list[list[list[int]]] = []
        item_act_lens: list[list[int]] = []
        item_max_lens: list[int] = []
        for prefix_ids, action_space in encoded_items:
            seqs: list[list[int]] = []
            act_lens: list[int] = []
            for act in action_space:
                act_ids = self.tokenizer.encode(act.strip(), add_special_tokens=False)
                if not act_ids:
                    act_ids = [self.tokenizer.eos_token_id]
                full = (prefix_ids + act_ids)[-self.config.max_seq_len :]
                seqs.append(full)
                act_lens.append(min(len(act_ids), len(full) - 1))
            item_seqs.append(seqs)
            item_act_lens.append(act_lens)
            item_max_lens.append(max(len(s) for s in seqs))

        def _run_chunk(indices: list[int]) -> list[torch.Tensor]:
            flat_seqs: list[list[int]] = []
            flat_alens: list[int] = []
            spans: list[tuple[int, int]] = []
            in_tok_sum = 0
            out_tok_sum = 0
            for idx in indices:
                p_ids, _ = encoded_items[idx]
                s_list = item_seqs[idx]
                a_list = item_act_lens[idx]
                st = len(flat_seqs)
                flat_seqs.extend(s_list)
                flat_alens.extend(a_list)
                spans.append((st, len(flat_seqs)))
                in_tok_sum += len(p_ids)
                out_tok_sum += sum(a_list)

            max_len = max(len(s) for s in flat_seqs)
            bsz = len(flat_seqs)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self._device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self._device)
            for row, seq in enumerate(flat_seqs):
                slen = len(seq)
                input_ids[row, :slen] = torch.tensor(seq, dtype=torch.long, device=self._device)
                attn_mask[row, :slen] = 1

            t0 = time.perf_counter()
            use_ckpt = bool(self.config.gradient_checkpointing or getattr(self, "_auto_grad_ckpt", False))
            turbo_lm = os.environ.get("MNPGBN_FAST_BATCH", "0") == "1"
            base_model = self.model.get_base_model() if turbo_lm else None
            lm_head = (
                base_model.get_output_embeddings()
                if (base_model is not None and hasattr(base_model, "model") and hasattr(base_model, "get_output_embeddings"))
                else None
            )
            use_action_only = bool(turbo_lm and base_model is not None and hasattr(base_model, "model") and lm_head is not None)
            gc_tok_thresh = 1850 if turbo_lm else 1750
            gc_target = base_model if base_model is not None else self.model

            if track_grad:
                if use_ckpt:
                    if not self.model.training:
                        self.model.train()
                elif (bsz * max_len) > gc_tok_thresh:
                    try:
                        if hasattr(gc_target, "enable_input_require_grads"):
                            gc_target.enable_input_require_grads()
                    except Exception:
                        pass
                    gc_target.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                    if not self.model.training:
                        self.model.train()
                else:
                    gc_target.gradient_checkpointing_disable()
                    if not self.model.training:
                        self.model.train()
                if use_action_only:
                    h_out = base_model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
                else:
                    logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            else:
                if not use_ckpt:
                    gc_target.gradient_checkpointing_disable()
                was_tr = self.model.training
                self.model.eval()
                try:
                    with torch.no_grad():
                        if use_action_only:
                            h_out = base_model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
                        else:
                            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
                finally:
                    if was_tr:
                        self.model.train()
            dt = time.perf_counter() - t0

            flat_scores: list[torch.Tensor] = []
            total_tokens = sum(len(s) for s in flat_seqs)
            if use_action_only:
                row_idx: list[int] = []
                pos_idx: list[int] = []
                tgt_ids: list[int] = []
                splits: list[int] = []
                for row, (seq, alen) in enumerate(zip(flat_seqs, flat_alens)):
                    slen = len(seq)
                    for k in range(alen):
                        row_idx.append(row)
                        pos_idx.append(slen - alen - 1 + k)
                        tgt_ids.append(seq[slen - alen + k])
                    splits.append(alen)
                r_t = torch.tensor(row_idx, dtype=torch.long, device=self._device)
                p_t = torch.tensor(pos_idx, dtype=torch.long, device=self._device)
                t_t = torch.tensor(tgt_ids, dtype=torch.long, device=self._device)
                act_logits = lm_head(h_out[r_t, p_t, :]).float()
                tok_lp = F.log_softmax(act_logits, dim=-1).gather(-1, t_t.unsqueeze(-1)).squeeze(-1)
                flat_scores = [chunk.mean() for chunk in torch.split(tok_lp, splits)]
                del h_out, act_logits
            else:
                for row, (seq, alen) in enumerate(zip(flat_seqs, flat_alens)):
                    slen = len(seq)
                    shift_logits = logits[row, slen - alen - 1 : slen - 1, :].float()
                    shift_targets = input_ids[row, slen - alen : slen]
                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    tok_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
                    flat_scores.append(tok_lp.mean())
                del logits
            flops_factor = 6.0 if track_grad else 2.0
            self.accounting.wall_clock_seconds += dt
            self.accounting.estimated_tflops += (flops_factor * self._num_base_params * total_tokens) / 1e12
            if not track_grad:
                self.accounting.teacher_forward_calls += len(indices)
                self.accounting.teacher_input_tokens += in_tok_sum
                self.accounting.teacher_output_tokens += out_tok_sum

            return [torch.stack(flat_scores[st:ed], dim=0) for st, ed in spans]

        cap_seqs = max(1, int(max_batch_seqs))
        cap_toks = max(512, int(max_padded_tokens))
        chunk_items: list[int] = []
        chunk_seq_count = 0
        chunk_max_len = 0

        for idx, seqs in enumerate(item_seqs):
            n_s = len(seqs)
            new_seq_cnt = chunk_seq_count + n_s
            new_max_len = max(chunk_max_len, item_max_lens[idx])
            if chunk_items and (new_seq_cnt > cap_seqs or (new_seq_cnt * new_max_len) > cap_toks):
                yield chunk_items, _run_chunk(chunk_items)
                chunk_items = []
                chunk_seq_count = 0
                chunk_max_len = 0
            chunk_items.append(idx)
            chunk_seq_count += n_s
            chunk_max_len = max(chunk_max_len, item_max_lens[idx])

        if chunk_items:
            yield chunk_items, _run_chunk(chunk_items)

    def _batched_multi_items_logprobs(
        self,
        encoded_items: list[tuple[list[int], list[str]]],
        *,
        track_grad: bool,
        max_batch_seqs: int = 32,
        max_padded_tokens: int = 11000,
    ) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for _idxs, chunk_scores in self._iter_batched_multi_items_logprobs(
            encoded_items,
            track_grad=track_grad,
            max_batch_seqs=max_batch_seqs,
            max_padded_tokens=max_padded_tokens,
        ):
            out.extend(chunk_scores)
        return out

    def _has_chat_bos_prefix(self, text: str) -> bool:
        bos = getattr(self.tokenizer, "bos_token", None)
        return (
            (isinstance(bos, str) and len(bos) > 0 and text.startswith(bos))
            or text.startswith("[gMASK]<sop>")
            or text.startswith("<|im_start|>")
            or text.startswith("<｜begin▁of▁sentence｜>")
        )

    def _run_teacher_cot_prefix(self, prefix_text: str) -> str:
        """Offline frozen 7B teacher short verification scratchpad ending right at `Final Action: `."""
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
        """Single-token batched neural Yes/No entailment check using frozen 7B weights (zero decoding loop)."""
        if not rules:
            return []
        pad_id = int(self.tokenizer.pad_token_id)

        # Extract concise observed facts cleanly from prompt without altering values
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
            ids = self._encode_chat_text(text)[-self.config.max_seq_len :]
            seqs.append(ids)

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
        for row, seq in enumerate(seqs):
            slen = len(seq)
            total_tokens += slen
            last_logits = logits[row, slen - 1, :].float()
            pair = torch.stack([last_logits[self._yes_token_id], last_logits[self._no_token_id]])
            p_yes = float(F.softmax(pair, dim=-1)[0].item())
            probs_yes.append(p_yes)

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
        """Single-token batched neural Yes/No entailment where each candidate has its own scoped evidence."""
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
            "\nNote: No direct override authorization was found in retained active policies. "
            "Check the 'Scoped Fallback ONLY for ...' scope condition in the Retained Fallback Policy above: "
            "answer Yes ONLY if this Task / Query specifically matches that exact stated fallback scope; "
            "if the Task / Query is for a different request type or action scope, you MUST answer No."
            if fallback_stage
            else ""
        )

        def _encode_probe_msg(cand_str: str, ev_block_str: str) -> list[int]:
            user_msg = (
                f"Retained Evidence:\n{ev_block_str}\n\n"
                f"Task / Query:\n{prompt}\n\n"
                f"Candidate Answer / Action: {cand_str}{stage_note}\n"
                "Does the Retained Evidence above authorize or substantiate this Candidate Answer / Action for "
                "this task/subject (assuming interactive user confirmation is handled, unless an explicit "
                "'Prerequisite Clearance' or 'Required Premise A' record is stated as mandatory and missing)? "
                "Answer strictly Yes or No."
            )
            text = self._apply_chat_template_safe(
                [
                    {"role": "system", "content": sys_nl},
                    {"role": "user", "content": user_msg},
                ]
            )
            return self._encode_chat_text(text)[-self.config.max_seq_len :]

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
            seqs.append(_encode_probe_msg(cand, "\n\n".join(ev_chunks)))

        # Contextual Prior Calibration (Zhao et al., ICML 2021): append 1 null-evidence reference row
        # in the same batched forward pass to remove excess conservative "No" prior bias (e.g., GLM-4)
        # while leaving balanced backbones (e.g., Qwen3.5 where md_null >= -2.8) untouched.
        ref_cand = cand_ev_pairs[non_empty_indices[0]][0]
        null_seq = _encode_probe_msg(ref_cand, "[E1] [No retained evidence records exist for this subject or policy.]")
        seqs.append(null_seq)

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

        null_logits = logits[batch_size - 1, len(null_seq) - 1, :].float()
        md_null = float(
            (torch.logsumexp(null_logits[self._yes_token_ids], dim=0)
             - torch.logsumexp(null_logits[self._no_token_ids], dim=0)).item()
        )
        prior_shift = max(0.0, float(self.config.teacher_prior_floor) - md_null)

        results = [0.0 for _ in cand_ev_pairs]
        total_tokens = len(null_seq)
        for row, (orig_idx, seq) in enumerate(zip(non_empty_indices, seqs[:-1])):
            slen = len(seq)
            total_tokens += slen
            last_logits = logits[row, slen - 1, :].float()
            md_ev = float(
                (torch.logsumexp(last_logits[self._yes_token_ids], dim=0)
                 - torch.logsumexp(last_logits[self._no_token_ids], dim=0)).item()
            )
            results[orig_idx] = float(torch.sigmoid(torch.tensor(md_ev + prior_shift)).item())

        self.accounting.wall_clock_seconds += dt
        self.accounting.teacher_forward_calls += 1
        self.accounting.teacher_input_tokens += total_tokens
        self.accounting.teacher_output_tokens += batch_size
        self.accounting.estimated_tflops += (2.0 * self._num_base_params * total_tokens) / 1e12
        return results

    def _batched_nl_candidate_yes_probs(
        self,
        prompt: str,
        candidates: list[str],
        evidence_items: list[SourceExperience],
        *,
        fallback_stage: bool = False,
    ) -> list[float]:
        """Single-token batched neural Yes/No entailment over natural-language passages/memories/policies."""
        if not candidates or not evidence_items:
            return [0.0 for _ in candidates]
        return self._batched_nl_pair_yes_probs(
            prompt,
            [(cand, evidence_items) for cand in candidates],
            fallback_stage=fallback_stage,
        )

    def _nl_evidence_teacher_dist(
        self,
        prompt: str,
        action_space: list[str],
        context_evidence: list[SourceExperience],
    ) -> dict[str, float]:
        """Frozen 7B/9B natural-language atomic Yes/No entailment teacher (Mem2ActBench / tau2-bench)."""
        thr = self.config.teacher_clause_threshold
        specific_ev = [e for e in context_evidence if e.kind in {"passage", "memory", "policy_clause"}]
        fallback_ev = [e for e in context_evidence if e.kind == "fallback_clause"]
        non_clarify = [a for a in action_space if a not in {"ask_clarify", "skip_action"}]
        action_typed = any(e.kind in {"policy_clause", "fallback_clause"} for e in context_evidence)

        with self.teacher_mode():
            # Stage 1: Verify candidates against specific retained passages/memories/policies
            if specific_ev and non_clarify:
                if action_typed:
                    spec_pairs = [
                        (a, [e for e in specific_ev if (not e.output_action) or e.output_action == a])
                        for a in non_clarify
                    ]
                    spec_probs = self._batched_nl_pair_yes_probs(prompt, spec_pairs)
                else:
                    spec_probs = self._batched_nl_candidate_yes_probs(prompt, non_clarify, specific_ev)
                spec_hits = [(p, a) for p, a in zip(spec_probs, non_clarify) if p >= thr]
                if spec_hits:
                    best_p, best_act = max(spec_hits, key=lambda pair: pair[0])
                    return self._make_calibrated_dist(best_act, action_space, min(0.97, max(0.75, best_p)))

            # Stage 2: If no specific authorization survived, check retained fallback clauses
            if fallback_ev and non_clarify:
                if action_typed:
                    fb_pairs = [
                        (a, [e for e in fallback_ev if (not e.output_action) or e.output_action == a])
                        for a in non_clarify
                    ]
                    fb_probs = self._batched_nl_pair_yes_probs(prompt, fb_pairs, fallback_stage=True)
                else:
                    fb_probs = self._batched_nl_candidate_yes_probs(
                        prompt, non_clarify, fallback_ev, fallback_stage=True
                    )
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
        """Two-round neural atomic clause verification + deterministic specificity precedence.

        Automatically dispatches natural-language evidence (Mem2ActBench / tau2-bench)
        to `_nl_evidence_teacher_dist` while keeping structured synthetic rules on the two-round
        premise + execution clause verifier.
        """
        thr = self.config.teacher_clause_threshold
        premise_rules = [e for e in context_evidence if e.kind == "premise_rule"]
        exec_rules = [e for e in context_evidence if e.kind in {"rule", "fallback_rule"}]
        nl_ev = [e for e in context_evidence if e.kind in {"passage", "memory", "policy_clause", "fallback_clause"}]
        if nl_ev and not (premise_rules or exec_rules):
            return self._nl_evidence_teacher_dist(prompt, action_space, context_evidence)

        with self.teacher_mode():
            # Round 1: Neural verification of premise rules
            derived_flags: dict[str, float] = {}
            if premise_rules:
                prem_probs = self._batched_clause_yes_probs(prompt, premise_rules, [])
                for exp, p_yes in zip(premise_rules, prem_probs):
                    if p_yes >= thr and exp.intermediate_state:
                        derived_flags[exp.intermediate_state] = max(
                            derived_flags.get(exp.intermediate_state, 0.0), p_yes
                        )

            # Handle intermediate premise probe queries directly from Round 1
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

            # Round 2: Neural verification of specific + fallback execution rules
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

    def predict_action_dist_batch(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        temperature: float = 1.0,
        max_batch_seqs: int = 32,
    ) -> list[dict[str, float]]:
        if not items:
            return []
        encoded: list[tuple[list[int], list[str]]] = []
        for prompt, action_space in items:
            prefix = self._build_prefix(prompt, action_space, context_evidence=None, cot_mode=False)
            encoded.append((self._encode_chat_text(prefix), action_space))

        if use_adapter:
            was_train = self.model.training
            self.model.eval()
            eval_seqs = max(max_batch_seqs, 64) if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1" else max_batch_seqs
            eval_toks = 24000 if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1" else 11000
            try:
                score_list = self._batched_multi_items_logprobs(
                    encoded, track_grad=False, max_batch_seqs=eval_seqs, max_padded_tokens=eval_toks
                )
            finally:
                if was_train:
                    self.model.train()
        else:
            eval_seqs = max(max_batch_seqs, 64) if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1" else max_batch_seqs
            eval_toks = 24000 if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1" else 11000
            with self.teacher_mode():
                score_list = self._batched_multi_items_logprobs(
                    encoded, track_grad=False, max_batch_seqs=eval_seqs, max_padded_tokens=eval_toks
                )

        inv_temp = 1.0 / max(temperature, 1e-4)
        out_dists: list[dict[str, float]] = []
        for scores, (_p, action_space) in zip(score_list, items):
            probs = F.softmax(scores * inv_temp, dim=-1).detach().cpu().tolist()
            out_dists.append({act: float(p) for act, p in zip(action_space, probs)})
        return out_dists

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

    def action_log_probs_batch_tensor(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        max_batch_seqs: int = 10,
    ) -> list[torch.Tensor]:
        if not items:
            return []
        encoded: list[tuple[list[int], list[str]]] = []
        for prompt, action_space in items:
            prefix = self._build_prefix(prompt, action_space, context_evidence=None)
            encoded.append((self._encode_chat_text(prefix), action_space))

        if use_adapter:
            raw_list = self._batched_multi_items_logprobs(
                encoded, track_grad=True, max_batch_seqs=max_batch_seqs, max_padded_tokens=2600
            )
        else:
            with self.teacher_mode():
                raw_list = self._batched_multi_items_logprobs(
                    encoded, track_grad=False, max_batch_seqs=max_batch_seqs, max_padded_tokens=11000
                )
        return [F.log_softmax(raw, dim=-1) for raw in raw_list]

    def iter_log_probs_chunks(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        max_batch_seqs: int = 8,
        max_grad_tokens: int = 1750,
    ) -> Iterator[tuple[list[int], list[torch.Tensor]]]:
        if not items:
            return
        encoded: list[tuple[list[int], list[str]]] = []
        for prompt, action_space in items:
            prefix = self._build_prefix(prompt, action_space, context_evidence=None)
            encoded.append((self._encode_chat_text(prefix), action_space))

        if use_adapter:
            if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1" and not getattr(self, "_auto_grad_ckpt", False):
                eff_seqs = max(8, min(int(max_batch_seqs), 12))
                eff_toks = int(os.environ.get("MNPGBN_BATCH_GRAD_TOKS", "1250"))
            elif getattr(self, "_auto_grad_ckpt", False):
                eff_seqs = min(int(max_batch_seqs), 6)
                eff_toks = min(int(max_grad_tokens), 1200)
            else:
                eff_seqs = min(int(max_batch_seqs), 8)
                eff_toks = min(int(max_grad_tokens), 1750)
            for idxs, raw_list in self._iter_batched_multi_items_logprobs(
                encoded,
                track_grad=True,
                max_batch_seqs=eff_seqs,
                max_padded_tokens=eff_toks,
            ):
                yield idxs, [F.log_softmax(raw, dim=-1) for raw in raw_list]
        else:
            with self.teacher_mode():
                for idxs, raw_list in self._iter_batched_multi_items_logprobs(
                    encoded,
                    track_grad=False,
                    max_batch_seqs=max_batch_seqs,
                    max_padded_tokens=11000,
                ):
                    yield idxs, [F.log_softmax(raw, dim=-1) for raw in raw_list]

    def sequence_nll_tensor(
        self,
        prompt: str,
        target_action: str,
        *,
        action_space: list[str] | None = None,
        use_adapter: bool = True,
    ) -> torch.Tensor:
        space = list(action_space) if action_space else [target_action]
        if target_action not in space:
            space.append(target_action)
        log_probs = self.action_log_probs_tensor(prompt, space, use_adapter=use_adapter)
        return -log_probs[space.index(target_action)]

    def hidden_representation(self, prompt: str, *, use_adapter: bool = False) -> torch.Tensor:
        prefix = self._build_prefix(prompt, ["action"], context_evidence=None)
        ids = self._encode_chat_text(prefix)[-self.config.max_seq_len :]
        inp = torch.tensor([ids], dtype=torch.long, device=self._device)
        ctx = self.teacher_mode() if not use_adapter else _nullcontext()
        with ctx, torch.no_grad():
            out = self.model(input_ids=inp, output_hidden_states=True)
            last_h = out.hidden_states[-1][0, -1, :].float()
        return F.normalize(last_h, dim=-1).cpu()

    def hidden_representation_batch(
        self,
        prompts: list[str],
        *,
        use_adapter: bool = False,
        batch_size: int = 32,
    ) -> list[torch.Tensor]:
        if not prompts:
            return []
        pad_id = int(self.tokenizer.pad_token_id)
        all_ids = [
            self._encode_chat_text(self._build_prefix(p, ["action"], context_evidence=None))[-self.config.max_seq_len :]
            for p in prompts
        ]
        vecs: list[torch.Tensor] = []
        ctx = self.teacher_mode() if not use_adapter else _nullcontext()
        was_train = self.model.training
        self.model.eval()
        try:
            with ctx, torch.no_grad():
                step = max(1, int(batch_size))
                for start in range(0, len(all_ids), step):
                    chunk = all_ids[start : start + step]
                    max_len = max(len(s) for s in chunk)
                    bsz = len(chunk)
                    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self._device)
                    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=self._device)
                    for row, seq in enumerate(chunk):
                        inp[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self._device)
                        attn[row, : len(seq)] = 1
                    out = self.model(input_ids=inp, attention_mask=attn, output_hidden_states=True)
                    last_layer = out.hidden_states[-1]
                    for row, seq in enumerate(chunk):
                        h_i = last_layer[row, len(seq) - 1, :].float()
                        vecs.append(F.normalize(h_i, dim=-1).cpu())
        finally:
            if was_train:
                self.model.train()
        return vecs

    def hidden_representation_tensor(
        self,
        prompt: str,
        *,
        layer_fraction: float = 0.30,
        use_adapter: bool = True,
        target_action: str | None = None,
    ) -> torch.Tensor:
        """Token-level intermediate hidden states [T_tail, H] at layer_fraction (WMDP-RMU, ICML 2024)."""
        t0 = time.perf_counter()
        prefix = self._build_prefix(prompt, ["action"], context_evidence=None)
        if target_action:
            full_text = f"{prefix} {target_action.strip()}"
        else:
            full_text = prefix
        ids = self._encode_chat_text(full_text)[-self.config.max_seq_len :]
        inp = torch.tensor([ids], dtype=torch.long, device=self._device)
        # Keep the final tail tokens covering the user task + action tokens for faithful token-level RMU
        tail = min(len(ids), 48)
        if use_adapter:
            out = self.model(input_ids=inp, output_hidden_states=True)
            n_layers = len(out.hidden_states) - 1
            layer_idx = max(1, min(n_layers, int(round(n_layers * layer_fraction))))
            h = out.hidden_states[layer_idx][0, -tail:, :].float()
        else:
            with self.teacher_mode(), torch.no_grad():
                out = self.model(input_ids=inp, output_hidden_states=True)
                n_layers = len(out.hidden_states) - 1
                layer_idx = max(1, min(n_layers, int(round(n_layers * layer_fraction))))
                h = out.hidden_states[layer_idx][0, -tail:, :].float()
        dt = time.perf_counter() - t0
        self.accounting.wall_clock_seconds += dt
        self.accounting.estimated_tflops += ((6.0 if use_adapter else 2.0) * self._num_base_params * len(ids)) / 1e12
        return h

    def rmu_layer_parameters(self, layer_fraction: float = 0.30, num_layers: int = 3) -> list[torch.nn.Parameter]:
        """Select LoRA parameters in [layer_idx - num_layers + 1 .. layer_idx] matching WMDP-RMU."""
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 32))
        target_end = max(1, min(n_layers, int(round(n_layers * layer_fraction))))
        # Transformer block indices are 0-based; hidden_states[layer_idx] is output of block (layer_idx - 1)
        end_block = max(0, target_end - 1)
        start_block = max(0, end_block - max(1, num_layers) + 1)
        target_tokens = {f".layers.{i}." for i in range(start_block, end_block + 1)}
        selected = [
            p
            for name, p in self.model.named_parameters()
            if "lora_" in name and p.requires_grad and any(tok in name for tok in target_tokens)
        ]
        return selected if selected else self.lora_parameters()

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

    def generate_text_batch(
        self,
        system_prompt: str,
        user_prompts: list[str],
        *,
        max_new_tokens: int = 80,
        batch_size: int = 8,
    ) -> list[str]:
        """Greedy left-padded batched generation with frozen base weights (PlugMem Structuring & Reasoning)."""
        if not user_prompts:
            return []
        if os.environ.get("MNPGBN_FAST_BATCH", "0") == "1":
            batch_size = max(int(batch_size), 24)
        outputs: list[str] = []
        prev_pad_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        self._set_use_cache(self.model, True)
        try:
            with self.teacher_mode(), torch.no_grad():
                for start in range(0, len(user_prompts), max(1, batch_size)):
                    chunk = user_prompts[start : start + max(1, batch_size)]
                    texts = [
                        self._apply_chat_template_safe(
                            [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": u},
                            ]
                        )
                        for u in chunk
                    ]
                    enc = self.tokenizer(
                        texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max(256, self.config.max_seq_len - max_new_tokens),
                        add_special_tokens=not self._has_chat_bos_prefix(texts[0]),
                    ).to(self._device)
                    prompt_padded_len = int(enc["input_ids"].shape[1])
                    in_tokens = int(enc["attention_mask"].sum().item())

                    t0 = time.perf_counter()
                    gen_out = self.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    dt = time.perf_counter() - t0

                    gen_only = gen_out[:, prompt_padded_len:]
                    out_tokens = 0
                    for row in range(gen_only.shape[0]):
                        row_ids = gen_only[row]
                        # Count non-pad generated tokens accurately
                        non_pad = int((row_ids != self.tokenizer.pad_token_id).sum().item())
                        out_tokens += non_pad
                        decoded = self.tokenizer.decode(row_ids, skip_special_tokens=True).strip()
                        if "</think>" in decoded:
                            decoded = decoded.split("</think>")[-1].strip()
                        outputs.append(decoded)

                    total_tokens = in_tokens + out_tokens
                    self.accounting.wall_clock_seconds += dt
                    self.accounting.teacher_forward_calls += 1
                    self.accounting.teacher_input_tokens += in_tokens
                    self.accounting.teacher_output_tokens += out_tokens
                    self.accounting.estimated_tflops += (2.0 * self._num_base_params * total_tokens) / 1e12
        finally:
            self._set_use_cache(self.model, False)
            self.tokenizer.padding_side = prev_pad_side
        return outputs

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

        # Deterministic zero-hallucination in-distribution surface de-correlation
        self.accounting.paraphrase_calls += 1
        if tool_match is None:
            out = re.sub(r"\(Ticket T_[A-Za-z0-9_]+\)", f"(Ticket T_SYN{seed:04d})", prompt)
            out = re.sub(r"\[Task qa_[A-Za-z0-9_]+\]", f"[Task qa_syn_{seed:04d}]", out)
            # In-distribution instruction tail rotation (preserves exact header/evidence schema)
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
        """Tier-2: Ask frozen 7B to minimally flip one withdrawn condition to a retained-evidence condition."""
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
    """Factory creating either the 7B HuggingFace+PEFT engine or the CPU PyTorch LoRA engine."""
    if config.backend in {"hf_lora", "hf_7b"}:
        return HuggingFaceLoRAEngine(config)
    if config.backend == "tiny_pytorch":
        return TinyPyTorchLoRAEngine(config)
    raise ValueError(f"Unknown engine backend: {config.backend}")
