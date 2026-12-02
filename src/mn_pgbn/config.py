"""Configuration loader supporting YAML/JSON with portable model-path resolution."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from mn_pgbn.models.base_engine import ModelConfig
from mn_pgbn.pipeline import (
    MNPGBNConfig,
    Phase0Config,
    Phase2Config,
    Phase3Config,
    Phase4Config,
    Phase5Config,
)


def _parse_scalar(val: str) -> Any:
    val = val.strip()
    if val.startswith(('"', "'")) and val.endswith(('"', "'")) and len(val) >= 2:
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() in {"null", "none"}:
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_scalar(part) for part in inner.split(",")] if inner else []
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _simple_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key, rest = key.strip(), rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def load_config_dict(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except ImportError:
        return _simple_yaml_load(text)


def _filter_fields(cls, raw_sub: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw_sub.items() if k in allowed}


def resolve_model_path(configured_name_or_path: str) -> str:
    """Resolve model path cleanly: CLI/env override -> local mirror directory -> HuggingFace Hub ID."""
    env_override = os.environ.get("MNPGBN_MODEL_PATH", "").strip()
    if env_override:
        return env_override

    p = Path(configured_name_or_path)
    if p.exists():
        return str(p)

    # Support offline GPU clusters storing HuggingFace checkpoints under MNPGBN_MODEL_DIR or ./models
    leaf = configured_name_or_path.rstrip("/").split("/")[-1]
    search_roots = []
    if os.environ.get("MNPGBN_MODEL_DIR"):
        search_roots.append(Path(os.environ["MNPGBN_MODEL_DIR"]))
    search_roots.append(Path("models"))
    for root in search_roots:
        cand = root / leaf
        if cand.exists():
            return str(cand)

    return configured_name_or_path


def build_configs_from_dict(
    raw: dict[str, Any], *, model_path_override: str | None = None
) -> tuple[ModelConfig, MNPGBNConfig, dict[str, Any]]:
    model_raw = dict(raw.get("model", {}))
    if model_path_override:
        model_raw["model_name_or_path"] = model_path_override
    elif "model_name_or_path" in model_raw:
        model_raw["model_name_or_path"] = resolve_model_path(str(model_raw["model_name_or_path"]))

    model_cfg = ModelConfig(**_filter_fields(ModelConfig, model_raw))
    pgbn_raw = raw.get("pgbn", {})
    pgbn_cfg = MNPGBNConfig(
        phase0=Phase0Config(**_filter_fields(Phase0Config, pgbn_raw.get("phase0", {}))),
        phase2=Phase2Config(**_filter_fields(Phase2Config, pgbn_raw.get("phase2", {}))),
        phase3=Phase3Config(**_filter_fields(Phase3Config, pgbn_raw.get("phase3", {}))),
        phase4=Phase4Config(**_filter_fields(Phase4Config, pgbn_raw.get("phase4", {}))),
        phase5=Phase5Config(**_filter_fields(Phase5Config, pgbn_raw.get("phase5", {}))),
    )
    return model_cfg, pgbn_cfg, raw
