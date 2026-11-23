"""Load scenario.yaml + variants/<variant>.yaml (read-only YAML parsing; nothing under scenario/ is ever executed)."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def scenario_dir(episode: str) -> Path:
    return REPO_ROOT / "scenario" / episode


def load_scenario(episode: str, variant: str, root: Path | None = None) -> tuple[dict, dict, Path]:
    """Return (scenario dict, variant dict, scenario directory)."""
    d = Path(root) if root is not None else scenario_dir(episode)
    with open(d / "scenario.yaml", "r", encoding="utf-8") as f:
        scenario = yaml.safe_load(f)
    vfile = d / "variants" / f"{variant}.yaml"
    if not vfile.exists():
        known = sorted(p.stem for p in (d / "variants").glob("*.yaml"))
        raise ValueError(f"unknown variant {variant!r}; available: {known}")
    with open(vfile, "r", encoding="utf-8") as f:
        var = yaml.safe_load(f)
    return scenario, var, d


def merged_limits(variant_criteria: dict | None, defaults: dict) -> dict:
    """Variant yaml overrides shared defaults, but only where it gives a real (non-null) value."""
    out = dict(defaults)
    for k, v in (variant_criteria or {}).items():
        if v is None or (isinstance(v, list) and all(x is None for x in v)):
            continue
        out[k] = v
    return out
