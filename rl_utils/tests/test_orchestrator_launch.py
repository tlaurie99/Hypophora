"""Review round 3 T2: re-running poll_training after a partial failure must not launch a run twice."""
import shutil
import types

import pytest

from orchestrator.nodes import training as T
from orchestrator.paths import run_dir


def test_start_is_idempotent_after_partial_failure(monkeypatch):
    rid = "_pytest-launch"
    shutil.rmtree(run_dir(rid), ignore_errors=True)
    launched = []

    def fake_popen(args, **kw):
        launched.append(args[2])                       # "rl_utils.train" or "orchestrator.watchdog"
        if args[2] == "orchestrator.watchdog" and len(launched) == 2:
            raise OSError("watchdog Popen failed")     # fail AFTER the trainer started
        return types.SimpleNamespace(pid=4242)

    monkeypatch.setattr(T, "_popen", fake_popen)
    monkeypatch.setattr(T, "load_config", lambda: {"training": {"n_envs": 4}})
    run = {"run_id": rid, "variant": "hudson", "fairness": "nodelay", "seed": 0, "status": "pending", "pids": {}}
    with pytest.raises(OSError):
        T._start(run, "us1549")
    monkeypatch.setattr(T, "_owned", lambda pid, run_id: True)    # the first trainer is still alive
    r = T._start(run, "us1549")
    assert r["status"] == "running" and r["pids"]["trainer"] == 4242
    assert launched.count("rl_utils.train") == 1, launched
    monkeypatch.setattr(T, "_owned", lambda pid, run_id: False)   # dead -> a fresh launch is allowed
    T._start(run, "us1549")
    assert launched.count("rl_utils.train") == 2, launched
    shutil.rmtree(run_dir(rid), ignore_errors=True)
