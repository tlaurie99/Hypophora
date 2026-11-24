"""Episode dashboard: a read-only local web server over the project files (runs/, scenario/, rl_utils/).

    .venv/Scripts/python -m tools.dashboard.server --episode us1549 [--port 8765]
    -> http://127.0.0.1:8765

Binds to 127.0.0.1 only. Never writes anything. Never unpickles anything (no .zip checkpoints are opened).
Files under runs/ and scenario/ are treated as data: parsed as JSON / YAML / parquet, never executed.

API (all JSON):
  /api/attempts                   live + archived attempts (every /api/* call takes ?attempt=<id>)
  /api/state                      overview: runs (status, latest metrics, progress, ETA), shared stages, cost, configs
  /api/metrics?src=<src>          metrics.jsonl lines of a run (src = run id) or of the shared stages (src = "_shared")
  /api/events?src=<src>           watchdog events.jsonl
  /api/diag?src=<src>             PPO update diagnostics reconstructed from checkpoints (ppo_diag_backfill.jsonl, tools/backfill_ppo_diag.py)
  /api/traj_index                 available eval trajectories: [{src, stage, seeds}]  (stage "final" = end of run)
  /api/traj?src=&stage=&seed=     one eval flight: {"columns": {name: [values]}} (state subset + reward per term)
  /api/fdr                        Sully's FDR track (ground truth), 1 Hz, t >= 0
  /api/reward_spec                stages, terms, parameters from the reward yaml
  /api/assumptions                [A]-tagged items, env fidelity gaps, open TODOs, human decisions (markdown)
  /api/scenario                   scenario.yaml parsed (initial state, timeline, success criteria, airports, NTSB findings)
  /api/variants                   variants/*.yaml parsed, keyed by variant
  /api/docs                       links to the episode's documents
  /files/<path>                   raw project file (allow-listed folders and extensions only)
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
RUNS_LIVE = ROOT / "runs"
ARCHIVE = RUNS_LIVE / "_archive"
_req = threading.local()


def runs_root() -> Path:
    """runs/ (live) or runs/_archive/<attempt>/ for this request (?attempt=<name>)."""
    return getattr(_req, "root", RUNS_LIVE)


def attempts() -> list[dict]:
    out = [{"id": "", "label": "Live (runs/)", "live": True}]
    if SHOW_ARCHIVES and ARCHIVE.exists():
        for d in sorted((x for x in ARCHIVE.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True):
            diag = d / "DIAGNOSIS.md"
            out.append({"id": d.name, "label": d.name, "live": False,
                        "diagnosis": diag.relative_to(ROOT).as_posix() if diag.exists() else None})
    return out
ALLOWED_DIRS = ("runs/_archive", "scenario", "rl_utils/rewards", "rl_utils/envs", "rl_utils/configs", "story", "video_editor")
ALLOWED_ROOT_FILES = ("Summary_episode_1.md",)
ALLOWED_EXT = {".md", ".yaml", ".yml", ".txt", ".pdf", ".csv", ".json", ".py"}
CELL_STAGES = ("navigation", "touchdown", "waypoints")
TRAJ_COLS = ["t_s", "phase", "lat_deg", "lon_deg", "x_east_m", "y_north_m", "alt_msl_ft", "alt_agl_ft",
             "airspeed_kcas", "groundspeed_kt", "vertical_speed_fpm", "pitch_deg", "roll_deg", "heading_true_deg",
             "aoa_deg", "nz_g", "flap_lever", "flap_pos_deg", "gear_pos", "alpha_prot_deg",
             "action_pitch", "action_roll", "action_flap", "reward"]

EPISODE = "us1549"


# ----------------------------------------------------------------------------------------------------------------------
# readers (all tolerant of half-written files: the trainer appends while we read)
# ----------------------------------------------------------------------------------------------------------------------
def _clean(o):
    """JSON-safe: NaN/inf -> None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "isoformat"):          # YAML dates/datetimes
        return o.isoformat()
    return o


def _json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _jsonl(path: Path) -> list[dict]:
    out = []
    try:
        raw = path.read_bytes()
    except OSError:
        return out
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass   # partial last line
    return out


def _yaml(path: Path, default=None):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return default


_cache: "collections.OrderedDict" = __import__("collections").OrderedDict()
CACHE_MAX = 48            # entries (parsed metrics / trajectories); least recently used are dropped (memory)
SHOW_ARCHIVES = False     # --archives: list and serve runs/_archive/<attempt> too (off by default: live runs only)


_cache_lock = threading.Lock()


def _cached(key, path: Path, loader):
    """Re-read a file only when its mtime/size changed."""
    try:
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        return loader(path)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] == sig:
            _cache.move_to_end(key)
            return hit[1]
    val = loader(path)
    with _cache_lock:
        _cache[key] = (sig, val)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX:
            _cache.popitem(last=False)
    return val


# ----------------------------------------------------------------------------------------------------------------------
# sources: run dirs and the shared-stage dir
# ----------------------------------------------------------------------------------------------------------------------
def shared_dir() -> Path | None:
    root = runs_root()
    if root == RUNS_LIVE:
        cfg = _yaml(ROOT / "rl_utils" / "configs" / f"{EPISODE}_train.yaml", {}) or {}
        if not ((cfg.get("shared") or {}).get("stages") or []):
            return None   # two-phase curriculum: nothing is shared, so never show a stale shared dir from an older attempt
        base = root / "_shared"
        if not base.exists():
            return None
        cands = [d for d in base.iterdir() if d.is_dir() and d.name.startswith(EPISODE + "-")]
    else:   # archived attempt: shared dir kept beside the run dirs (optionally prefixed _shared_), or under _shared/
        pat = rf"(_shared_)?{EPISODE}-s\d+-[0-9a-f]+"
        cands = [d for d in root.iterdir() if d.is_dir() and re.fullmatch(pat, d.name)]
        if (root / "_shared").is_dir():
            cands += [d for d in (root / "_shared").iterdir() if d.is_dir() and re.fullmatch(pat, d.name)]
    cands = [d for d in cands if (d / "metrics.jsonl").exists() or (d / "model_final.zip").exists()]
    return max(cands, key=lambda d: d.stat().st_mtime) if cands else None


def src_dir(src: str) -> Path | None:
    if src == "_shared":
        return shared_dir()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", src or ""):
        return None
    d = runs_root() / src
    return d if d.is_dir() else None


def planned_runs() -> list[dict]:
    scen = _yaml(ROOT / "scenario" / EPISODE / "scenario.yaml", {}) or {}
    m = scen.get("training_matrix") or {}
    seeds = m.get("seeds") or [0]
    if isinstance(seeds, dict):
        seeds = seeds.get("train") or [0]
    out = []
    for v in m.get("variants") or []:
        for f in m.get("fairness") or ["nodelay"]:
            for s in seeds:
                base = f"{EPISODE}-{v}-{f}-s{s}"
                # newest requeue wins: base, base-r2, base-r3 ...
                dirs = [d for d in runs_root().glob(base + "*") if re.fullmatch(re.escape(base) + r"(-r\d+)?", d.name)]
                rid = max(dirs, key=lambda d: int((re.search(r"-r(\d+)$", d.name) or [0, 1])[1])).name if dirs else base
                out.append({"run_id": rid, "variant": v, "fairness": f, "seed": int(s)})
    return out


def _last_by_stage(lines: list[dict]) -> dict:
    out = {}
    for m in lines:
        out[m.get("stage")] = m
    return out


def run_state(r: dict, budget: float | None) -> dict:
    d = runs_root() / r["run_id"]
    st = _json(d / "status.json", {}) or {}
    lines = _cached(("m", str(d)), d / "metrics.jsonl", _jsonl)
    status = st.get("status") or ("pending" if not d.exists() else "starting")
    if status in ("running", "starting") and runs_root() != RUNS_LIVE:
        status = "stopped"      # archived attempt: whatever was running was stopped when it was archived
    if status == "running":
        # A killed trainer never updates status.json. The trainer logs every eval (~1 min), so a log untouched for
        # 15 min means the process is gone (the orchestrator marks it failed on its next poll).
        try:
            if time.time() - (d / "trainer.log").stat().st_mtime > 900:
                status = "stalled"
        except OSError:
            pass
    last = lines[-1] if lines else None
    by_stage = _last_by_stage(lines)
    cell_steps = sum(int(by_stage[s]["stage_steps"]) for s in CELL_STAGES if s in by_stage)
    in_cell = bool(last and last.get("stage") in CELL_STAGES)
    eta = None
    if status == "running" and in_cell and budget and last.get("chunk_fps"):
        eta = max(budget - cell_steps, 0) / max(last["chunk_fps"], 1e-6)
    events = _jsonl(d / "events.jsonl")
    try:
        updated = (d / "metrics.jsonl").stat().st_mtime
    except OSError:
        updated = None
    trimmed = None
    if last:
        trimmed = {k: last.get(k) for k in ("timesteps", "stage", "stage_steps", "fps", "chunk_fps", "wall_s",
                                             "success_rate", "ep_reward_mean", "entropy", "action_std",
                                             "episodes_total", "outcomes", "criteria")}
        trimmed["eval_mean_score"] = (last.get("eval") or {}).get("mean_score")
        trimmed["eval_outcomes"] = (last.get("eval") or {}).get("outcomes")
        trimmed["window"] = last.get("window")
    return {**r, "status": status, "error": st.get("error"), "n_lines": len(lines), "last": trimmed,
            "stages_seen": list(by_stage.keys()), "cell_steps": cell_steps, "budget": budget, "eta_s": eta,
            "updated": updated, "events": events, "stage_history": _json(d / "stage_history.json"),
            "eval_summary": _json(d / "eval_summary.json")}


def cost_total() -> dict:
    tot, by = 0.0, {}
    for e in _cached(("cost",), ROOT / "orchestrator" / "cost_log.jsonl", _jsonl):
        u = e.get("usd") or 0.0
        tot += u
        by[e.get("node", "?")] = by.get(e.get("node", "?"), 0.0) + u
    return {"usd": round(tot, 2), "by_node": {k: round(v, 2) for k, v in by.items()}, "cap_usd": 60.0}


def state() -> dict:
    cfg = _yaml(ROOT / "rl_utils" / "configs" / f"{EPISODE}_train.yaml", {}) or {}
    budget = cfg.get("cell_budget_steps")
    runs = [run_state(r, budget) for r in planned_runs()]
    sd = shared_dir()
    shared = None
    if sd is not None:
        lines = _cached(("m", str(sd)), sd / "metrics.jsonl", _jsonl)
        shared = {"dir": sd.relative_to(ROOT).as_posix(), "done": (sd / "model_final.zip").exists(),
                  "lock": _json(sd / "lock"), "n_lines": len(lines), "last": lines[-1] if lines else None,
                  "stage_history": _json(sd / "stage_history.json")}
    scen = _yaml(ROOT / "scenario" / EPISODE / "scenario.yaml", {}) or {}
    root = runs_root()
    return _clean({"episode": EPISODE, "title": scen.get("title"), "now": time.time(), "runs": runs,
                   "attempt": "" if root == RUNS_LIVE else root.name, "attempts": attempts(),
                   "shared": shared, "cost": cost_total(), "train_config": cfg,
                   "stage_order": [s for s in ("control", "energy", "navigation", "touchdown", "waypoints")]})


# ----------------------------------------------------------------------------------------------------------------------
# trajectories and ground truth
# ----------------------------------------------------------------------------------------------------------------------
def traj_index() -> list[dict]:
    out = []
    srcs = [("_shared", shared_dir())] + [(r["run_id"], runs_root() / r["run_id"]) for r in planned_runs()]
    for src, d in srcs:
        if d is None or not (d / "trajectories").exists():
            continue
        t = d / "trajectories"
        final = sorted(int(p.stem[3:]) for p in t.glob("ep_*.parquet"))
        if final:
            out.append({"src": src, "stage": "final", "seeds": final})
        for sd in sorted(p for p in t.iterdir() if p.is_dir()):
            seeds = sorted(int(p.stem[3:]) for p in sd.glob("ep_*.parquet"))
            if seeds:
                out.append({"src": src, "stage": sd.name, "seeds": seeds})
        # A stage's eval flights are written only when it ENDS; until then show its best-so-far eval flight
        # (trajectories/best/<stage>.parquet, rewritten on every new best return) so the Flights tab is never empty.
        have = {e["stage"] for e in out if e["src"] == src}
        for mp in sorted((t / "best").glob("*.json")) if (t / "best").is_dir() else []:
            stage = mp.stem
            if stage in have or not (t / "best" / f"{stage}.parquet").exists():
                continue
            try:
                meta = json.loads(mp.read_text())
            except (OSError, ValueError):
                continue
            out.append({"src": src, "stage": stage, "seeds": [int(meta.get("seed", 1000))], "best": meta})
    return out


def traj(src: str, stage: str, seed: int) -> dict | None:
    import pandas as pd
    d = src_dir(src)
    if d is None or not re.fullmatch(r"[a-z_]+", stage):
        return None
    p = d / "trajectories" / (f"ep_{seed}.parquet" if stage == "final" else f"{stage}/ep_{seed}.parquet")
    if not p.exists():
        p = d / "trajectories" / "best" / f"{stage}.parquet"   # stage still running: its best-so-far eval flight
        if stage == "final" or not p.exists():
            return None

    def load(path):
        df = pd.read_parquet(path)
        cols = [c for c in TRAJ_COLS if c in df.columns] + [c for c in df.columns if c.startswith("r_")]
        df = df[cols]
        out = {}
        for c in cols:
            s = df[c]
            if s.dtype.kind == "f":
                out[c] = [None if v != v else round(float(v), 4) for v in s.tolist()]
            else:
                out[c] = [None if v is None or (isinstance(v, float) and v != v) else v for v in s.tolist()]
        return {"src": src, "stage": stage, "seed": seed, "n": len(df), "columns": out}

    return _clean(_cached(("t", str(p)), p, load))


# ----------------------------------------------------------------------------------------------------------------------
# best eval flight per stage (trainer: trajectories/best/<stage>.parquet + .json, rewritten only on a new best return)
# ----------------------------------------------------------------------------------------------------------------------
SHARED_STAGES = ("control", "energy")
BEST_MAX_ROWS = 3000


def _best_dir(run: str, stage: str) -> Path | None:
    """Cells keep navigation/touchdown; control/energy live in the shared dir (trained once for every cell)."""
    if not re.fullmatch(r"[a-z_]+", stage or ""):
        return None
    d = src_dir("_shared" if (stage in SHARED_STAGES or run == "_shared") else run)
    if d is None:
        return None
    b = d / "trajectories" / "best"
    return b if b.is_dir() else None


def best_index() -> dict:
    """{run_id: [{stage, ...meta}]} for every planned cell (shared stages mapped in) plus "_shared". JSON only (cheap)."""
    def metas(d: Path | None, stages) -> list[dict]:
        out = []
        if d is None:
            return out
        b = d / "trajectories" / "best"
        for st in stages:
            m = _json(b / f"{st}.json")
            if m and (b / f"{st}.parquet").exists():
                out.append(_clean({**m, "stage": st}))
        return out
    sh = metas(shared_dir(), SHARED_STAGES)
    res = {"_shared": sh}
    for r in planned_runs():
        res[r["run_id"]] = sh + metas(runs_root() / r["run_id"], CELL_STAGES)
    return res


def best_traj(run: str, stage: str) -> dict | None:
    import pandas as pd
    b = _best_dir(run, stage)
    if b is None or not (b / f"{stage}.parquet").exists():
        return None
    meta = _json(b / f"{stage}.json", {}) or {}

    def load(path):
        df = pd.read_parquet(path)
        replay_until = None
        if "phase" in df.columns:
            rp = df.loc[df["phase"] == "replay", "t_s"] if "t_s" in df.columns else []
            replay_until = float(rp.max()) if len(rp) else None
            df = df[df["phase"] != "start"]          # the reset row carries no reward
        n = len(df)
        stride = max(1, math.ceil(n / BEST_MAX_ROWS))   # per-tick values: stride-sample, never bin-sum
        df = df.iloc[::stride]
        terms = {}
        for c in [c for c in df.columns if c.startswith("r_")]:
            v = df[c].astype(float).fillna(0.0)
            if (v.abs() > 1e-12).any():
                terms[c[2:]] = [round(float(x), 6) for x in v.tolist()]
        t = [round(float(x), 3) for x in df["t_s"].astype(float).tolist()] if "t_s" in df.columns else list(range(len(df)))
        tot = [round(float(x), 6) for x in df["reward"].astype(float).fillna(0.0).tolist()] if "reward" in df.columns else None
        return {"n_ticks": n, "stride": stride, "t_s": t, "terms": terms, "total": tot, "replay_until": replay_until}

    body = _cached(("best", str(b / f"{stage}.parquet")), b / f"{stage}.parquet", load)
    return _clean({"run": run, "stage": stage, "meta": meta, **body})


def fdr() -> dict:
    import pandas as pd

    def load(path):
        df = pd.read_parquet(path)
        df = df[df.t_since_strike_s >= 0]
        cols = ["t_since_strike_s", "lat_deg", "lon_deg", "pressure_alt_ft", "radio_alt1_ft", "airspeed_ind_kt",
                "pitch_deg", "roll_deg", "nz_g", "aoa_l_deg", "flap_lever_pos", "vs_fpm_from_pressure_alt"]
        cols = [c for c in cols if c in df.columns]
        num = lambda v: None if v is None or v != v else (round(float(v), 5) if isinstance(v, (int, float)) else v)  # noqa: E731
        return _clean({c: [num(v) for v in df[c].tolist()] for c in cols})

    return _cached(("fdr",), ROOT / "scenario" / EPISODE / "ground_truth.parquet", load)


# ----------------------------------------------------------------------------------------------------------------------
# reward spec, assumptions, docs
# ----------------------------------------------------------------------------------------------------------------------
def reward_spec() -> dict:
    def load(path):
        s = yaml.safe_load(path.read_text(encoding="utf-8"))
        defs = {}
        for tid, d in (s.get("core", {}).get("terms") or {}).items():
            defs[tid] = {**d, "origin": "core"}
        stages = []
        for name, st in (s.get("stages") or {}).items():
            for tid, d in (st.get("terms") or {}).items():
                defs[tid] = {**d, "origin": name}
            aw = st.get("advance_when") or {}
            stages.append({"name": name, "order": st.get("order"), "chapter": st.get("story_chapter"),
                           "shared": st.get("shared", False), "terminals": st.get("terminals"),
                           "active_weights": st.get("active_weights") or {}, "advance_rules": aw.get("all") or [],
                           "final": bool(aw.get("final_stage")), "stop_when": aw.get("stop_when"),
                           "confirm_eval": aw.get("confirm_eval"), "note": st.get("expectation_note")})
        terms = {tid: {k: d.get(k) for k in ("type", "unit", "formula", "why", "active_when", "origin", "applies_to")}
                 for tid, d in defs.items()}
        params = {k: v for k, v in (s.get("parameters") or {}).items() if isinstance(v, dict)}
        variants = {}
        for v, vd in (s.get("variants") or {}).items():
            variants[v] = {"outcomes": {o: {k: od.get(k) for k in ("score", "condition")}
                                        for o, od in (vd.get("outcomes") or {}).items()}}
        return _clean({"assembly": s.get("assembly"), "stages": sorted(stages, key=lambda x: x["order"] or 0),
                       "terms": terms, "parameters": params, "variants": variants,
                       "invariants": s.get("invariants"), "trainer_notes": s.get("trainer_notes")})

    return _cached(("rs",), ROOT / "rl_utils" / "rewards" / f"{EPISODE}_reward.yaml", load)


def _tagged_lines(path: Path, tag_re: str) -> list[dict]:
    """Lines carrying a tag, with their YAML key path (from indentation)."""
    out, stack = [], []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for i, line in enumerate(lines, 1):
        m = re.match(r"^(\s*)(?:-\s+)?([A-Za-z0-9_]+):", line)
        if m:
            ind = len(m.group(1))
            while stack and stack[-1][0] >= ind:
                stack.pop()
            stack.append((ind, m.group(2)))
        if re.search(tag_re, line):
            text = line.strip()
            out.append({"file": path.relative_to(ROOT).as_posix(), "line": i,
                        "key": ".".join(k for _, k in stack), "text": text})
    return out


def assumptions() -> dict:
    files = [ROOT / "scenario" / EPISODE / "scenario.yaml", ROOT / "rl_utils" / "envs" / f"{EPISODE}_env_spec.yaml",
             ROOT / "rl_utils" / "rewards" / f"{EPISODE}_reward.yaml", ROOT / "rl_utils" / "configs" / f"{EPISODE}_train.yaml"]
    tagged, todos = [], []
    for f in files:
        tagged += _tagged_lines(f, r"\[A\]")
        todos += _tagged_lines(f, r"TODO")
    rs = _yaml(ROOT / "rl_utils" / "rewards" / f"{EPISODE}_reward.yaml", {}) or {}
    params = [{"name": k, **{kk: v.get(kk) for kk in ("value", "unit", "tag", "src")}}
              for k, v in (rs.get("parameters") or {}).items() if isinstance(v, dict)]
    env = _yaml(ROOT / "rl_utils" / "envs" / f"{EPISODE}_env_spec.yaml", {}) or {}
    gaps = (env.get("aircraft") or {}).get("fidelity_gaps") or []
    try:
        decisions_md = (ROOT / "Summary_episode_1.md").read_text(encoding="utf-8")
    except OSError:
        decisions_md = ""
    return _clean({"tagged": tagged, "todos": todos, "reward_parameters": params, "fidelity_gaps": gaps,
                   "open_items": rs.get("open_items") or [], "decisions_md": decisions_md,
                   "env_assumptions": (env.get("outcomes") or {}).get("assumptions") or []})


def docs() -> list[dict]:
    ep = f"scenario/{EPISODE}"
    items = [
        ("Decisions", "Episode summary & decisions", "Summary_episode_1.md", "Every human decision and sim-to-real gap"),
        ("Scenario", "Brief", f"{ep}/brief.md", "What the episode is about"),
        ("Scenario", "Scenario definition", f"{ep}/scenario.yaml", "Initial state, timeline, success criteria, airports"),
        ("Scenario", "Sources & fact register", f"{ep}/sources.md", "Verified vs reported facts, with citations"),
        ("Scenario", "Hudson variant", f"{ep}/variants/hudson.yaml", ""),
        ("Scenario", "LaGuardia variant", f"{ep}/variants/lga.yaml", ""),
        ("Scenario", "Teterboro variant", f"{ep}/variants/teb.yaml", ""),
        ("Primary sources", "NTSB AAR-10/03 (PDF)", f"{ep}/raw/AAR1003.pdf", "The accident report"),
        ("Environment", "Env spec", f"rl_utils/envs/{EPISODE}_env_spec.yaml", "Physics model, fidelity gaps, outcomes"),
        ("Reward", "Reward spec", f"rl_utils/rewards/{EPISODE}_reward.yaml", "Source of truth for every term"),
        ("Reward", "Reward summary (GATE 2)", f"rl_utils/rewards/{EPISODE}_reward_summary.md", "Readable design rationale"),
        ("Training", "Trainer config", f"rl_utils/configs/{EPISODE}_train.yaml", "PPO settings, stage limits, budget"),
    ]
    out = [{"group": g, "title": t, "path": p, "desc": d, "exists": (ROOT / p).exists()} for g, t, p, d in items]
    docket = ROOT / ep / "raw" / "docket"
    if docket.exists():
        for p in sorted(docket.glob("*.pdf")):
            out.append({"group": "Primary sources", "title": p.stem.replace("_", " "), "path": p.relative_to(ROOT).as_posix(),
                        "desc": "NTSB public docket", "exists": True})
    for p in sorted((ROOT / "story" / EPISODE).glob("*.md")) if (ROOT / "story" / EPISODE).exists() else []:
        out.append({"group": "Story", "title": p.stem, "path": p.relative_to(ROOT).as_posix(), "desc": "", "exists": True})
    return out


def file_path(rel: str) -> Path | None:
    rel = unquote(rel).replace("\\", "/").lstrip("/")
    if ".." in rel.split("/") or rel.startswith(".") or "/." in rel:
        return None
    p = (ROOT / rel).resolve()
    try:
        r = p.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    ok = r in ALLOWED_ROOT_FILES or any(r.startswith(d + "/") for d in ALLOWED_DIRS)
    return p if ok and p.suffix.lower() in ALLOWED_EXT and p.is_file() else None


# ----------------------------------------------------------------------------------------------------------------------
# http
# ----------------------------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        att = q.get("attempt", "")
        _req.root = (ARCHIVE / att) if SHOW_ARCHIVES and re.fullmatch(r"[A-Za-z0-9_.-]+", att) and (ARCHIVE / att).is_dir() else RUNS_LIVE
        try:
            if u.path == "/api/state":
                return self._json(state())
            if u.path == "/api/metrics":
                d = src_dir(q.get("src", ""))
                return self._json({"lines": _clean(_jsonl(d / "metrics.jsonl")) if d else []})
            if u.path == "/api/diag":
                d = src_dir(q.get("src", ""))
                return self._json({"lines": _clean(_jsonl(d / "ppo_diag_backfill.jsonl")) if d else []})
            if u.path == "/api/events":
                d = src_dir(q.get("src", ""))
                return self._json({"events": _jsonl(d / "events.jsonl") if d else []})
            if u.path == "/api/traj_index":
                return self._json(traj_index())
            if u.path == "/api/traj":
                t = traj(q.get("src", ""), q.get("stage", "final"), int(q.get("seed", "1000")))
                return self._json(t) if t else self._json({"error": "not found"}, 404)
            if u.path == "/api/best_index":
                return self._json(best_index())
            if u.path == "/api/best_traj":
                t = best_traj(q.get("run", ""), q.get("stage", ""))
                return self._json(t) if t else self._json({"error": "no best flight yet"}, 404)
            if u.path == "/api/fdr":
                return self._json(fdr())
            if u.path == "/api/reward_spec":
                return self._json(reward_spec())
            if u.path == "/api/assumptions":
                return self._json(assumptions())
            if u.path == "/api/attempts":
                return self._json(attempts())
            if u.path == "/api/scenario":
                return self._json(_clean(_yaml(ROOT / "scenario" / EPISODE / "scenario.yaml", {}) or {}))
            if u.path == "/api/variants":
                vd = ROOT / "scenario" / EPISODE / "variants"
                return self._json(_clean({p.stem: _yaml(p, {}) for p in sorted(vd.glob("*.yaml"))}))
            if u.path == "/api/docs":
                return self._json(docs())
            if u.path.startswith("/files/"):
                p = file_path(u.path[len("/files/"):])
                if p is None:
                    return self._send(404, b"not found", "text/plain")
                ctype = "application/pdf" if p.suffix == ".pdf" else "text/plain; charset=utf-8"
                return self._send(200, p.read_bytes(), ctype)
            # static
            rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
            p = (STATIC / rel).resolve()
            if STATIC in p.parents or p == STATIC / "index.html":
                if p.is_file():
                    ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                    if p.suffix == ".js":
                        ctype = "text/javascript"
                    return self._send(200, p.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))
            return self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:   # keep serving; show the error to the page
            try:
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            except OSError:
                pass


def main():
    global EPISODE, SHOW_ARCHIVES
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="us1549")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--archives", action="store_true", help="also show archived attempts (runs/_archive); default: live runs only")
    a = ap.parse_args()
    EPISODE = a.episode
    SHOW_ARCHIVES = a.archives
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"dashboard: http://127.0.0.1:{a.port}  (episode {EPISODE})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
