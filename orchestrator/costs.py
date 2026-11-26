"""Per-call token/cost log -> orchestrator/cost_log.jsonl. Summarize with `cli costs`.
Also enforces the episode budget mid-run: see budget.py."""
import json
import math
import sys
import time
from collections import defaultdict

from langchain_core.callbacks import BaseCallbackHandler

from .notify import notify
from .paths import ORCH

COST_LOG = ORCH / "cost_log.jsonl"
WRITE_5M, WRITE_1H = 1.25, 2.0   # cache-write multipliers on the input price

# The LLM node running right now: {"episode", "cap", "node"}. Set by budget.budgeted (one graph per process).
ACTIVE: dict = {}


class BudgetExceeded(RuntimeError):
    """Episode spend reached its cap during an LLM node; the node is abandoned and gate_budget asks the human."""


def call_cost(prices: dict, uncached: int, cache_read: int, write_5m: int, output: int, write_1h: int = 0) -> float:
    p_in = prices.get("input", 0)
    return (uncached * p_in + write_5m * p_in * WRITE_5M + write_1h * p_in * WRITE_1H
            + cache_read * prices.get("cache_read", 0) + output * prices.get("output", 0)) / 1e6


def _records():
    if not COST_LOG.exists():
        return
    for line in COST_LOG.read_text(encoding="utf-8").splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue   # partial line from a crash


def spent_usd(episode: str) -> float:
    return sum(r.get("usd", 0) for r in _records() if r.get("episode") == episode)


def spend_line(episode: str, cap: float | None = None) -> str:
    s = f"{episode}: ${spent_usd(episode):.2f} spent"
    return s + (f" of ${cap:.2f} cap" if cap else "")


class CostLogger(BaseCallbackHandler):
    raise_error = True   # so BudgetExceeded stops the agent; logging faults are caught below instead

    def __init__(self, node: str, model: str, prices: dict):
        self.node, self.model, self.prices = node, model, prices

    def on_llm_end(self, response, **kwargs):
        usd = 0.0
        try:
            usd = self._log(response)
        except Exception as e:
            print(f"[costs] log failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        if ACTIVE and usd:
            self._check_budget(usd)

    def _log(self, response) -> float:
        total = 0.0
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
                usd = round(call_cost(self.prices, uncached, cache_read, w5m, output, w1h), 6)
                rec = {"ts": time.time(), "episode": ACTIVE.get("episode"), "node": self.node, "model": self.model,
                       "uncached_in": uncached, "cache_read": cache_read, "cache_write": cache_write,
                       "output": output, "usd": usd}
                with COST_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                total += usd
        return total

    def _check_budget(self, usd: float) -> None:
        from .llm import load_config
        ep, cap = ACTIVE["episode"], ACTIVE["cap"]
        after = spent_usd(ep)
        before = after - usd
        step = float(load_config().get("limits", {}).get("notify_every_usd", 5) or 0)
        if after >= cap:
            notify(f"{ep}: budget hit in {self.node} (${after:.2f} of ${cap:.2f}). Agent stopped; "
                   f"gate_budget is waiting for you.", title="Budget cap reached", priority="high", tags="money_with_wings")
            raise BudgetExceeded(f"{ep} spent ${after:.2f}, cap ${cap:.2f} (in {self.node})")
        if before < 0.8 * cap <= after:
            notify(f"{ep}: ${after:.2f} of ${cap:.2f} cap (80%). Running: {self.node}.",
                   title="Budget 80%", priority="high", tags="warning")
        elif step > 0 and math.floor(after / step) > math.floor(before / step):
            notify(f"{ep}: ${after:.2f} spent (cap ${cap:.2f}). Running: {self.node}.",
                   title="Spend update", priority="low", tags="moneybag")


def summarize() -> str:
    rows = defaultdict(lambda: defaultdict(float))
    for r in _records():
        agg = rows[r["node"]]
        agg["calls"] += 1
        for k in ("uncached_in", "cache_read", "cache_write", "output", "usd"):
            agg[k] += r[k]
    if not rows:
        return "No LLM calls logged yet."
    out = [f"{'node':<20}{'calls':>6}{'in':>11}{'cache_rd':>11}{'cache_wr':>11}{'out':>9}{'USD':>9}"]
    total = 0.0
    for node, a in sorted(rows.items(), key=lambda kv: -kv[1]["usd"]):
        total += a["usd"]
        out.append(f"{node:<20}{int(a['calls']):>6}{int(a['uncached_in']):>11,}{int(a['cache_read']):>11,}"
                   f"{int(a['cache_write']):>11,}{int(a['output']):>9,}{a['usd']:>9.2f}")
    out.append(f"{'TOTAL':<20}{'':>48}{total:>9.2f}")
    return "\n".join(out)
