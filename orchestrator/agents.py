"""Helpers for the two kinds of LLM nodes:
- run_agent: tool-using ReAct loop (research, env, reward, diagnose)
- one_shot: a single call with context pre-loaded by the node (questions, story, video)
"""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode, create_react_agent

from .llm import get_llm, load_config
from .paths import PROMPTS

DESIGN_DOC = PROMPTS.parent.parent / "autoBuild.md"
OUT_OF_STEPS = "Sorry, need more steps to process this request."   # create_react_agent's silent give-up


class LLMOutputError(RuntimeError):
    """The model stopped early (token cap, refusal) or returned unusable output."""


def load_prompt(name: str, with_design_doc: bool = True) -> str:
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    if with_design_doc:
        text += "\n\n---\n# Project design document (autoBuild.md)\n" + DESIGN_DOC.read_text(encoding="utf-8")
    return text


def _check_stop(msg) -> None:
    meta = getattr(msg, "response_metadata", None) or {}
    reason = meta.get("stop_reason")
    if reason == "max_tokens":
        raise LLMOutputError("Model hit max_tokens; output is truncated")
    if reason == "refusal":
        raise LLMOutputError(f"Model refused: {meta.get('stop_details')}")


def _text(msg) -> str:
    """Text blocks only. Claude responses also carry thinking blocks in `content`."""
    if isinstance(msg.content, str):
        return msg.content
    # Streamed responses can mix bare strings with block dicts: ['', {thinking...}, 'answer text'].
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in msg.content
                   if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text"))


def agent_steps(node: str) -> int:
    """Step cap for one agent run, from limits.agent_steps in models.yaml (~2 steps per LLM call + tool round)."""
    steps = load_config().get("limits", {}).get("agent_steps", {})
    return int(steps.get(node, steps.get("default", 80)))


def run_agent(node: str, prompt_name: str, task: str, tools: list, recursion_limit: int | None = None) -> tuple[bool, str]:
    """Returns (finished, final_text). finished=False when the agent ran out of steps or stopped
    early. Callers must still verify their deliverables exist."""
    recursion_limit = recursion_limit or agent_steps(node)
    # checkpointer=False: don't inherit the episode checkpointer. A re-run node starts a fresh
    # conversation; replaying an old one breaks if tools/prompts changed (thinking blocks are
    # bound to the exact tools + history they were created with).
    # handle_tool_errors: a failing tool returns its error to the agent instead of crashing the node.
    agent = create_react_agent(get_llm(node), ToolNode(tools, handle_tool_errors=True),
                               prompt=load_prompt(prompt_name), checkpointer=False)
    result = agent.invoke({"messages": [HumanMessage(task)]}, config={"recursion_limit": recursion_limit})
    last = result["messages"][-1]
    text = _text(last)
    try:
        _check_stop(last)
    except LLMOutputError as e:
        return False, str(e)
    if text.strip() == OUT_OF_STEPS:
        return False, f"{node} ran out of steps (limit {recursion_limit})"
    return True, text


def one_shot(node: str, prompt_name: str, task: str, with_design_doc: bool = False) -> str:
    msg = get_llm(node).invoke([SystemMessage(load_prompt(prompt_name, with_design_doc)), HumanMessage(task)])
    _check_stop(msg)
    text = _text(msg)
    if not text.strip():
        raise LLMOutputError(f"{node}: model returned no text")
    return text


def extract_json(text: str, expect: type = dict, required: tuple = ()):
    """The OUTERMOST JSON value of the expected type: fenced blocks first, then the whole text.
    Within a candidate, the longest successful decode wins, so a broken outer object can't silently
    yield one of its nested objects. `required` keys are checked on dicts."""
    dec = json.JSONDecoder()
    candidates = [m.group(1) for m in re.finditer(r"```[a-zA-Z]*\s*(.*?)```", text, re.S)] + [text]
    for cand in candidates:
        best, best_len = None, -1
        for i, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                val, end = dec.raw_decode(cand, i)
            except json.JSONDecodeError:
                continue
            if isinstance(val, expect) and end - i > best_len:
                best, best_len = val, end - i
        if best is not None:
            missing = [k for k in required if k not in best] if isinstance(best, dict) else []
            if missing:
                raise LLMOutputError(f"JSON is missing required keys {missing}: {text[:300]}")
            return best
    raise LLMOutputError(f"No JSON {expect.__name__} in model output: {text[:300]}")


def split_sections(text: str, names: list[str]) -> dict[str, str]:
    """Split on whole-line '=== NAME ===' markers (case-insensitive; tolerates ** or # around them),
    in the given order. The first section starts at the marker line just before the second section's
    first marker (so a preamble mention is skipped); each later section starts at the first marker
    after the previous one (so a recap inside a section can't reorder the output)."""
    pat = lambda n: re.compile(rf"^[\W_]*===\s*{n}\s*===[\W_]*$", re.M | re.I)
    starts = []
    pos = 0
    for i, name in enumerate(names):
        found = [m for m in pat(name).finditer(text) if m.start() >= pos]
        if i == 0 and len(names) > 1 and found:
            nxt = pat(names[1]).search(text, found[0].end())
            limit = nxt.start() if nxt else len(text)
            found = [m for m in found if m.start() < limit] or found
            m = found[-1]
        else:
            m = found[0] if found else None
        if not m:
            raise LLMOutputError(f"Missing section === {name} === in model output")
        starts.append((m.start(), m.end(), name))
        pos = m.end()
    out = {}
    for i, (_, end, name) in enumerate(starts):
        stop = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = text[end:stop].strip()
        if not body:
            raise LLMOutputError(f"Section === {name} === is empty")
        out[name] = body + "\n"
    return out
