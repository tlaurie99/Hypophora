"""Spend ledger for the rendering stage. Hard cap: $50 total (user instruction, 2026-11-24).

    python -m replay.render_budget                       # status
    python -m replay.render_budget check 29.99           # exit 1 if spending this would break the cap
    python -m replay.render_budget add 29.99 "A320 model (Fab)" --note "rigged, license: ..."
    python -m replay.render_budget plan 0 "Google 3D Tiles" --note "within free monthly calls"

Planned items count against the cap (they reserve budget) until they are added as spent or removed by editing the
ledger. Every paid step (model purchase, tile API overage, cloud GPU hours) must pass `check` first, and needs the
user's approval before the money is spent. Claude Code session tokens are not tracked here: run /cost in the session.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "video_editor" / "us1549" / "render" / "cost_ledger.json"
CAP = 50.0


def load() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return {"cap_usd": CAP, "entries": []}


def save(d: dict):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(d, indent=2), encoding="utf-8")


def totals(d: dict) -> tuple[float, float]:
    spent = sum(e["usd"] for e in d["entries"] if e["status"] == "spent")
    planned = sum(e["usd"] for e in d["entries"] if e["status"] == "planned")
    return spent, planned


def status(d: dict):
    spent, planned = totals(d)
    for e in d["entries"]:
        print(f"  {e['date']}  {e['status']:8s} ${e['usd']:7.2f}  {e['item']}  {e.get('note', '')}")
    print(f"spent ${spent:.2f} + planned ${planned:.2f} of ${d['cap_usd']:.2f} cap -> ${d['cap_usd'] - spent - planned:.2f} free")


def main(argv: list[str]):
    d = load()
    if not argv:
        status(d)
        save(d)
        return 0
    cmd, usd = argv[0], float(argv[1])
    spent, planned = totals(d)
    if spent + planned + usd > d["cap_usd"] + 1e-9:
        print(f"REFUSED: ${usd:.2f} would bring the total to ${spent + planned + usd:.2f} (cap ${d['cap_usd']:.2f})")
        return 1
    if cmd == "check":
        print(f"ok: ${d['cap_usd'] - spent - planned - usd:.2f} would remain")
        return 0
    if cmd in ("add", "plan"):
        note = argv[argv.index("--note") + 1] if "--note" in argv else ""
        d["entries"].append({"date": dt.date.today().isoformat(), "status": "spent" if cmd == "add" else "planned",
                             "usd": usd, "item": argv[2], "note": note})
        save(d)
        status(d)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
