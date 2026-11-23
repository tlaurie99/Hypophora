import os
from functools import lru_cache

import yaml
from langchain_core.language_models import BaseChatModel

from .costs import CostLogger
from .paths import CONFIG, ROOT


@lru_cache
def _dotenv() -> dict:
    """KEY=VALUE pairs from <project>/.env. Kept OUT of os.environ so tool subprocesses never
    inherit secrets; keys are handed to the LLM clients directly."""
    env = ROOT / ".env"
    out = {}
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():   # -sig: tolerate a BOM
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip()
            if v[:1] in "\"'" and v[-1:] == v[:1]:
                v = v[1:-1]
            else:
                v = v.split(" #", 1)[0].strip()   # inline comment
            out[k.strip()] = v
    return out


def secret(name: str) -> str | None:
    return os.environ.get(name) or _dotenv().get(name) or None


@lru_cache
def load_config() -> dict:
    return yaml.safe_load((CONFIG / "models.yaml").read_text(encoding="utf-8"))


def get_llm(node: str) -> BaseChatModel:
    cfg = load_config()
    tier = cfg["nodes"][node]
    t = cfg["tiers"][tier]
    callbacks = [CostLogger(node, t["model"], t.get("prices", {}))]

    if t["provider"] == "anthropic":
        from langchain_anthropic import ChatAnthropic
        key = secret("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (add it to .env or the environment)")
        # streaming: allows a large max_tokens (thinking + long outputs) without HTTP timeouts.
        # Top-level auto-caching: each call caches its full prefix so the next agent turn reads it
        # back at the cache_read price.
        return ChatAnthropic(model=t["model"], max_tokens=t.get("max_tokens", 64000), api_key=key,
                             streaming=True, timeout=t.get("timeout_s", 600), max_retries=4,
                             model_kwargs={"cache_control": {"type": "ephemeral"}},
                             callbacks=callbacks)

    if t["provider"] == "openai_compatible":
        from langchain_openai import ChatOpenAI
        base_url = t.get("base_url") or secret(t["base_url_env"])
        api_key = t.get("api_key") or secret(t["api_key_env"])
        return ChatOpenAI(model=t["model"], base_url=base_url, api_key=api_key, timeout=t.get("timeout_s", 600),
                          max_retries=4, callbacks=callbacks)

    raise ValueError(f"Unknown provider {t['provider']!r} for tier {tier!r}")
