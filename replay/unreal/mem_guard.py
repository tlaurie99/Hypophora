"""Memory guard for the Unreal editor: kill it before it takes the machine down.

    python -m replay.unreal.mem_guard <editor pid>

Started detached by launch.py for every build/render, so it outlives the shell (and the agent) that launched it, and
exits when the editor does. Twice the machine ran out of memory during renders (2026-11-26 a 4 GB Cesium cache;
2026-11-27 an 85 mm shore shot streaming far too many tiles, GPU memory spilling into system memory, then a driver
crash). A guard that watched only physical RAM % from inside the agent session missed the second one: the limit hit
was the commit charge, and the guard died with the session. This one polls every second and kills the editor when
  - physical memory load >= PHYS_PCT, or
  - commit charge >= COMMIT_PCT of the commit limit, or
  - the editor's own private bytes >= EDITOR_GB.
Every check and any kill go to C:/UE/CanAI_Render/Saved/mem_guard.log (and the kill to canai_render.json).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes

from replay.unreal.make_project import PROJECT_DIR

PHYS_PCT = 88.0
COMMIT_PCT = 88.0
EDITOR_GB = 18.0
LOG = PROJECT_DIR / "Saved" / "mem_guard.log"
STATUS = PROJECT_DIR / "Saved" / "canai_render.json"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE, STILL_ACTIVE = 0x1000, 0x00100000, 259
# 64-bit handles: without these, ctypes truncates the HANDLE to a C int and every query silently fails
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]


def system():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    commit_pct = 100.0 * (m.ullTotalPageFile - m.ullAvailPageFile) / m.ullTotalPageFile
    return float(m.dwMemoryLoad), commit_pct


def editor_private_gb(h) -> float:
    c = PROCESS_MEMORY_COUNTERS_EX()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
        return 0.0
    return c.PrivateUsage / 1024 ** 3


def alive(h) -> bool:
    code = wintypes.DWORD()
    return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == STILL_ACTIVE


def log(msg: str):
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def guard(pid: int):
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
    if not h:
        log(f"pid {pid}: cannot open process, guard not running")
        return
    log(f"guarding editor pid {pid}: phys>={PHYS_PCT}% commit>={COMMIT_PCT}% editor>={EDITOR_GB} GB")
    peak = [0.0, 0.0, 0.0]
    n = 0
    while alive(h):
        phys, commit = system()
        ed = editor_private_gb(h)
        peak = [max(peak[0], phys), max(peak[1], commit), max(peak[2], ed)]
        why = (f"physical {phys:.0f}%" if phys >= PHYS_PCT else f"commit {commit:.0f}%" if commit >= COMMIT_PCT
               else f"editor {ed:.1f} GB" if ed >= EDITOR_GB else None)
        if why:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            log(f"KILLED editor pid {pid}: {why} (phys {phys:.0f}%, commit {commit:.0f}%, editor {ed:.1f} GB)")
            try:
                s = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
                s.update(done=True, success=False, mem_guard_killed=why)
                STATUS.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
            return
        n += 1
        if n % 60 == 0:
            log(f"pid {pid}: phys {phys:.0f}% commit {commit:.0f}% editor {ed:.1f} GB")
        time.sleep(1.0)
    log(f"editor pid {pid} exited; peaks phys {peak[0]:.0f}% commit {peak[1]:.0f}% editor {peak[2]:.1f} GB")


if __name__ == "__main__":
    guard(int(sys.argv[1]))
