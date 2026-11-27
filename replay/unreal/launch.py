"""Launch the Unreal editor on the render project with a build or render script, detached from this shell.

    python -m replay.unreal.launch build      # runs Scripts/run_build.py (ue_build.main) after the editor loads
    python -m replay.unreal.launch render     # runs Scripts/run_render.py (ue_render.main)

CREATE_BREAKAWAY_FROM_JOB: the CLI's job object would otherwise kill the editor when the command returns
(memory: windows-trainer-launch). Progress: C:/UE/CanAI_Render/Saved/canai_build.json and Saved/Logs/CanAI_Render.log.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from replay.unreal.make_project import EDITOR, PROJECT, PROJECT_DIR

ROOT = Path(__file__).resolve().parents[2]  # repo root, for python -m
BREAKAWAY = 0x01000000
NEW_GROUP = 0x00000200


def launch(which: str) -> int:
    script = PROJECT_DIR / "Scripts" / f"run_{which}.py"
    # A force-closed editor leaves restore data, and the next launch then waits on a "restore packages?" dialog.
    # Builds save explicitly, so there is nothing to restore: keep the file aside (renamed, not deleted).
    restore = PROJECT_DIR / "Saved" / "Autosaves" / "PackageRestoreData.json"
    if restore.exists():
        restore.replace(restore.with_suffix(".json.stale"))
    # -ExecutePythonScript quits the editor right after the script returns (QUIT_EDITOR), which kills the async tile
    # sampling and the render queue; -ExecCmds "py <file>" runs the same file and leaves the editor open.
    args = [str(EDITOR), str(PROJECT), f"-ExecCmds=py {script.as_posix()}", "-log=CanAI_Render.log", "-nosplash", "-unattended"]  # -unattended: no modal dialogs (a "restore packages?" prompt after a killed editor blocked every launch)
    try:
        p = subprocess.Popen(args, creationflags=BREAKAWAY | NEW_GROUP, close_fds=True)
    except OSError:
        p = subprocess.Popen(args, creationflags=NEW_GROUP, close_fds=True)
    print(f"editor pid {p.pid}: {' '.join(args)}")
    # memory guard, detached like the editor so it outlives this shell (replay/unreal/mem_guard.py)
    g = [sys.executable, "-m", "replay.unreal.mem_guard", str(p.pid)]
    try:
        gp = subprocess.Popen(g, creationflags=BREAKAWAY | NEW_GROUP | 0x08000000, close_fds=True, cwd=ROOT)  # + CREATE_NO_WINDOW
    except OSError:
        gp = subprocess.Popen(g, creationflags=NEW_GROUP | 0x08000000, close_fds=True, cwd=ROOT)
    print(f"memory guard pid {gp.pid}")
    return p.pid


if __name__ == "__main__":
    launch(sys.argv[1] if len(sys.argv) > 1 else "build")
