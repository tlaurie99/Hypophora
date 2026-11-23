"""Per-call token/cost log -> orchestrator/cost_log.jsonl. Summarize with `cli costs`."""
import json
import time
from collections import defaultdict

from langchain_core.callbacks import BaseCallbackHandler

from .paths import ORCH

COST_LOG = ORCH / "cost_log.jsonl"
WRITE_5M, WRITE_1H = 1.25, 2.0   # cache-write multipliers on the input price


def call_cost(prices: dict, uncached: int, cache_read: int, write_5m: int, output: int, write_1h: int = 0) -> float:
    p_in = prices.get("input", 0)
    return (uncached * p_in + write_5m * p_in * WRITE_5M + write_1h * p_in * WRITE_1H
            + cache_read * prices.get("cache_read", 0) + output * prices.get("output", 0)) / 1e6


class CostLogger(BaseCallbackHandler):
    def __init__(self, node: str, model: str, prices: dict):
        self.node, self.model, self.prices = node, model, prices

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None)
                if not usage:
                    continue
                details = usage.get("input_token_details") or {}
                cache_read = details.get("cache_read", 0) or 0
                # langchain-anthropic reports writes under per-TTL keys and zeroes the generic key
                w1h = details.get("ephemeral_1h_input_tokens") or 0
                w5m = (details.get("ephemeral_5m_input_tokens") or 0) or (details.get("cache_creation") or 0)
                cache_write = w5m + w1h
                # langchain reports input_tokens as the total including cached tokens
                uncached = max(usage.get("input_tokens", 0) - cache_read - cache_write, 0)
                output = usage.get("output_tokens", 0)
                rec = {"ts": time.time(), "node": self.node, "model": self.model,
                       "uncached_in": uncached, "cache_read": cache_read, "cache_write": cache_write,
                       "output": output,
                       "usd": round(call_cost(self.prices, uncached, cache_read, w5m, output, w1h), 6)}
                with COST_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")


def summarize() -> str:
    if not COST_LOG.exists():
        return "No LLM calls logged yet."
    rows = defaultdict(lambda: defaultdict(float))
    for line in COST_LOG.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue   # partial line from a crash
        agg = rows[r["node"]]
        agg["calls"] += 1
        for k in ("uncached_in", "cache_read", "cache_write", "output", "usd"):
            agg[k] += r[k]
    out = [f"{'node':<20}{'calls':>6}{'in':>11}{'cache_rd':>11}{'cache_wr':>11}{'out':>9}{'USD':>9}"]
    total = 0.0
    for node, a in sorted(rows.items(), key=lambda kv: -kv[1]["usd"]):
        total += a["usd"]
        out.append(f"{node:<20}{int(a['calls']):>6}{int(a['uncached_in']):>11,}{int(a['cache_read']):>11,}"
                   f"{int(a['cache_write']):>11,}{int(a['output']):>9,}{a['usd']:>9.2f}")
    out.append(f"{'TOTAL':<20}{'':>48}{total:>9.2f}")
    return "\n".join(out)
