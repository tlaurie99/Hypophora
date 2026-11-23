# Orchestrator (LangGraph)

The design lives in `../autoBuild.md`. This folder implements that graph.

## Setup
```powershell
.venv\Scripts\activate
pip install -r requirements.txt
$env:ANTHROPIC_API_KEY = "..."        # frontier tier
ollama pull <model>                    # local tier; set the name in config/models.yaml
```

## Run (from the project root)
```powershell
python -m orchestrator.cli start  --episode us1549 --brief-file scenario/us1549/brief.md
python -m orchestrator.cli resume --episode us1549   # answer questions/gates, re-check training
python -m orchestrator.cli status --episode us1549
python -m orchestrator.cli graph                     # Mermaid diagram of the graph
```
State is checkpointed in `checkpoints.sqlite` (one thread per episode), so you can stop at any gate and come back days later.

## Layout
| File | Role |
|---|---|
| `graph.py` | Nodes and edges |
| `state.py` | State schema (holds artifact *paths*, not contents) |
| `gates.py` | Human gates and interview prompts (interrupt-only nodes) |
| `agents.py` | `run_agent` (tool-using, frontier) and `one_shot` (pre-loaded context, local) |
| `tools.py` | File/python/fetch tools, confined to the project root |
| `llm.py` + `config/models.yaml` | Node → tier → model mapping |
| `nodes/` | Node implementations, one file per stage |
| `watchdog.py` | Rule-based training monitor (no LLM), one process per run |
| `prompts/` | System prompts. Frontier agents also receive `autoBuild.md` |

## Not implemented yet
- `rl_utils/train.py` (SB3 PPO trainer). It's a stub that marks runs `failed` and documents its output contract.
- A web search tool for the Research agent (only `fetch_url` for now).
- Replay rendering and rough-cut assembly in `nodes/video.py`.
