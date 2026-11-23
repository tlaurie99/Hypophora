import json
import re

from ..agents import extract_json, one_shot, split_sections
from ..gates import consumed, feedback
from ..paths import ROOT, rel, video_dir
from ..state import EpisodeState

# "001. text", "**001.**", "- 001:", "[001]", "Line 001 -" ... but not prose like "155 people survived".
VO_LINE = re.compile(r"^\W*(?:line\s*)?(\d{3})(?:\*\*)?\s*[.:)\]\-]", re.M | re.I)


def video_planner(state: EpisodeState) -> dict:
    ep = state["episode"]
    d = video_dir(ep)
    (d / "vo").mkdir(parents=True, exist_ok=True)
    a = state["artifacts"]
    read = lambda k: (ROOT / a[k]).read_text(encoding="utf-8")
    task = (
        f"# Story beats\n{read('beats')}\n\n"
        f"# Narration script\n{read('script')}\n\n"
        f"# Results matrix\n{read('results_matrix')}\n\n"
        f"# Available runs\n{json.dumps([r['run_id'] for r in state['runs']])}\n"
        + feedback(state, "gate_final")
    )
    sections = split_sections(one_shot("video_planner", "video_planner", task), ["EDIT_PLAN", "VO_SCRIPT"])
    plan = extract_json(sections["EDIT_PLAN"], dict, required=("long_form", "shorts"))
    (d / "edit_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (d / "vo_script.md").write_text(sections["VO_SCRIPT"], encoding="utf-8")
    return {"artifacts": {"edit_plan": rel(d / "edit_plan.json"), "vo_script": rel(d / "vo_script.md")},
            **consumed("gate_final")}


def video_assemble(state: EpisodeState) -> dict:
    """Deterministic. Checks which VO takes exist; rendering + rough cut are TODO
    (FlightGear replay render -> overlays -> ffmpeg/MoviePy timeline -> NLE project export)."""
    ep = state["episode"]
    d = video_dir(ep)
    vo_script = (d / "vo_script.md").read_text(encoding="utf-8")
    line_ids = list(dict.fromkeys(VO_LINE.findall(vo_script)))
    recorded = {re.split(r"[_\- ]", p.stem)[0] for p in (d / "vo").glob("*.*")}
    missing = [i for i in line_ids if i not in recorded]
    status = (f"# Rough cut status\n\nVO lines in script: {len(line_ids)}\n"
              f"Recorded: {len(line_ids) - len(missing)}\nMissing: {', '.join(missing) or 'none'}\n\n"
              f"Record takes into {rel(d / 'vo')}/ named `<line>_*.wav` (e.g. `007_take2.wav`).\n"
              f"TODO: replay rendering and timeline assembly are not implemented yet.\n")
    (d / "rough_cut_status.md").write_text(status, encoding="utf-8")
    if not line_ids:
        error = "No numbered VO lines found in vo_script.md (expected lines like '001. ...')"
    else:
        error = f"{len(missing)} VO lines not yet recorded" if missing else ""
    return {"artifacts": {"rough_cut_status": rel(d / "rough_cut_status.md")}, "last_error": error}
