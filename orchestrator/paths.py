from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORCH = ROOT / "orchestrator"
PROMPTS = ORCH / "prompts"
CONFIG = ORCH / "config"
CHECKPOINT_DB = ORCH / "checkpoints.sqlite"


def scenario_dir(episode: str) -> Path:
    return ROOT / "scenario" / episode


def run_dir(run_id: str) -> Path:
    return ROOT / "runs" / run_id


def story_dir(episode: str) -> Path:
    return ROOT / "story" / episode


def video_dir(episode: str) -> Path:
    return ROOT / "video_editor" / episode


def rel(path: Path) -> str:
    """Project-relative path string, used for artifact pointers in state."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
