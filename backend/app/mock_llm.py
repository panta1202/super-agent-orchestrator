"""Deterministic offline stand-in for the LLM (LLM_PROTOCOL=mock).

It plays the part of a reasonable model so the whole system can be run, demoed and tested
without an API key. The main agent decides its next move from the conversation so far:
  1. dispatch character_designer, outline_writer, marketer in parallel
  2. retry a failed one once, dispatch the screenwriter with the outline as context
  3. dispatch a reviewer with the drafts
  4. if the reviewer says REVISE, send feedback to the screenwriter once
  5. merge everything (and name any gap) as the final answer

Markers in a task: "[split]" makes a sub-agent try to dispatch two sub-agents of its own.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .llm import ToolCall

A_ROLES = ["character_designer", "outline_writer", "marketer"]


def _id() -> str:
    return "toolu_" + uuid.uuid4().hex[:10]


def _spawn(role: str, task: str, context: str = "") -> ToolCall:
    return ToolCall(_id(), "spawn_agent", {"role": role, "task": task, "context": context})


def _history(messages: list[dict[str, Any]]):
    """Return (tool_uses, results_by_id) from the conversation."""
    uses: list[dict[str, Any]] = []
    results: dict[str, str] = {}
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            continue
        for b in c:
            if b["type"] == "tool_use":
                uses.append(b)
            elif b["type"] == "tool_result":
                results[b["tool_use_id"]] = str(b["content"])
    return uses, results


def _dispatched(messages) -> list[tuple[dict[str, Any], str | None]]:
    uses, results = _history(messages)
    return [(u["input"], results.get(u["id"])) for u in uses if u["name"] == "spawn_agent"]


def _bad(result: str | None) -> bool:
    return bool(result) and result.startswith(("FAILED", "REFUSED"))


def mock_respond(kind: str, system: str, messages, tools, meta) -> tuple[str, list[ToolCall]]:
    # Generic tool demo used by the "prep" endpoints.
    names = {t["name"] for t in tools or []}
    if "calculator" in names:
        return _calculator_demo(messages)
    if kind == "main":
        return _main(messages, tools)
    return _sub(messages, tools, meta)


# ------------------------------------------------------------------ main agent
def _main(messages, tools) -> tuple[str, list[ToolCall]]:
    task = str(messages[0]["content"])
    topic = task.strip().replace("\n", " ")[:200]
    disp = _dispatched(messages)

    def items(role: str):
        return [d for d in disp if d[0].get("role") == role]

    def last(role: str):
        it = items(role)
        return it[-1] if it else None

    if not tools:  # last step: no tools allowed, must answer now
        return _final(task, disp), []

    if not disp:
        ctx = f"User request: {topic}"
        return "", [
            _spawn("character_designer", "Write short character biographies (4 characters) for the series.", ctx),
            _spawn("outline_writer", "[split] Write a 10-episode outline, one line per episode.", ctx),
            _spawn("marketer", "Write a tagline and three promotional posts for the series.", ctx),
        ]

    calls: list[ToolCall] = []
    for role in A_ROLES:
        its = items(role)
        if its and _bad(its[-1][1]) and not its[-1][1].startswith("REFUSED") and len(its) == 1:
            ctx = f"User request: {topic}"
            calls.append(_spawn(role, its[0][0]["task"].replace("[split]", "").strip() + " Keep it under 120 words.", ctx))
    if last("screenwriter") is None:
        outline = last("outline_writer")
        outline_text = outline[1] if outline and not _bad(outline[1]) else "(outline unavailable, invent a minimal one)"
        calls.append(_spawn("screenwriter", "Write the script of episode 1 (about 150 words).", outline_text or ""))
    if calls:
        return "", calls

    if last("reviewer") is None:
        drafts = []
        for role in A_ROLES + ["screenwriter"]:
            it = last(role)
            if it and not _bad(it[1]):
                drafts.append(f"## {role}\n{it[1]}")
        return "", [_spawn("reviewer", "Review these drafts for consistency and quality.", "\n\n".join(drafts))]

    review = last("reviewer")
    if (review and review[1] and review[1].startswith("VERDICT: REVISE") and len(items("screenwriter")) < 2):
        sw = last("screenwriter")
        draft = sw[1] if sw and not _bad(sw[1]) else ""
        return "", [_spawn("screenwriter", "Revise episode 1 using the reviewer feedback. [revised]",
                           f"Previous draft:\n{draft}\n\nFeedback:\n{review[1]}")]
    return _final(task, disp), []


def _final(task: str, disp) -> str:
    latest: dict[str, str | None] = {}
    for inp, res in disp:
        latest[inp.get("role", "?")] = res
    sections = []
    titles = {"character_designer": "Characters", "outline_writer": "Episode outline",
              "screenwriter": "Episode 1 script", "marketer": "Promotion copy"}
    gaps = []
    for role, title in titles.items():
        res = latest.get(role)
        if res and not _bad(res):
            sections.append(f"## {title}\n{res}")
        else:
            gaps.append(role)
    out = "# Pre-production package\n\n" + "\n\n".join(sections)
    if gaps:
        out += "\n\n## Gaps\nThese parts could not be produced: " + ", ".join(gaps) + "."
    review = latest.get("reviewer")
    if review and review.startswith("VERDICT"):
        out += "\n\n## Review\n" + review.splitlines()[0]
    return out


# ------------------------------------------------------------------ sub-agents
def _sub(messages, tools, meta) -> tuple[str, list[ToolCall]]:
    role = str(meta.get("role", "agent"))
    first = str(messages[0]["content"])
    uses, results = _history(messages)
    spawns = [u for u in uses if u["name"] == "spawn_agent"]

    if "[split]" in first and not tools:
        return _text("outline_single", first), []
    if "[split]" in first and not uses:
        # Tries to delegate. If depth is exhausted the orchestrator answers "REFUSED".
        return "", [
            _spawn("outline_episodes_1_5", "Outline episodes 1-5, one line each.", "Series: suspense short drama"),
            _spawn("outline_episodes_6_10", "Outline episodes 6-10, one line each.", "Series: suspense short drama"),
        ]
    if "[split]" in first and spawns:
        got = [results.get(u["id"], "") for u in spawns]
        if all(_bad(g) for g in got):
            return _text("outline_single", first), []
        return "Outline\n" + "\n".join(g for g in got if not _bad(g)), []

    if role == "screenwriter" and "[revised]" not in first and not uses and tools:
        return "", [ToolCall(_id(), "count_words", {"text": _text("screenwriter", first)})]
    if role == "screenwriter" and uses and tools:
        n = next(iter(results.values()), "?")
        return _text("screenwriter", first) + f"\n(length check: {n} words)", []

    return _text(role, first), []


def _text(role: str, first: str) -> str:
    r = role.lower()
    if "character" in r:
        return ("Characters\n- Lin Xia, 32, forensic accountant who notices small numbers that do not add up.\n"
                "- Chen Mo, 35, her former partner, charming and hiding a debt.\n"
                "- Old Wu, 60, the building caretaker who has seen every tenant leave at night.\n"
                "- Su Yan, 28, a journalist who needs the story more than the truth.")
    if r.startswith("outline_episodes_1_5"):
        return "1. The ledger arrives\n2. A tenant vanishes\n3. Chen Mo returns\n4. The locked archive\n5. First witness lies"
    if r.startswith("outline_episodes_6_10"):
        return "6. Su Yan publishes\n7. The caretaker's key\n8. A second ledger\n9. Chen Mo's confession\n10. The last audit"
    if r.startswith("outline"):
        return "Outline\n" + "\n".join(f"{i}. Episode {i}: a new clue and a new lie" for i in range(1, 11))
    if "market" in r:
        return ("Tagline: Every number hides a lie.\n"
                "Post 1: One ledger. Ten episodes. Who is cooking the books?\n"
                "Post 2: Lin Xia counts what others ignore. Premiere Friday.\n"
                "Post 3: Guess the culprit before episode 5 and win a signed script.")
    if "review" in r:
        if "[revised]" in first or "Revised draft" in first:
            return "VERDICT: APPROVE\nThe revised script now sets up the ledger clearly. Names are consistent."
        return ("VERDICT: REVISE\n- Episode 1 opens too slowly; start with the missing ledger.\n"
                "- Chen Mo is mentioned before he is introduced.\n- End on a stronger hook.")
    if "screen" in r:
        if "[revised]" in first:
            return ("Revised draft - EPISODE 1\nINT. ARCHIVE - NIGHT. Lin Xia opens an empty drawer: the ledger is gone. "
                    "Old Wu stands in the door, keys in hand. 'Nobody comes here after ten.' "
                    "A phone buzzes: Chen Mo. Lin Xia lets it ring. On the desk, a fresh coffee ring is still warm.")
        return ("EPISODE 1\nINT. OFFICE - DAY. Lin Xia reviews accounts. Chen Mo walks in without knocking. "
                "They talk about old times for a while. Later, Lin Xia finds that a ledger is missing. "
                "She asks Old Wu, who shrugs.")
    return f"Result for role {role}: done."


# ------------------------------------------------------------------ prep demo
def _calculator_demo(messages) -> tuple[str, list[ToolCall]]:
    uses, results = _history(messages)
    if not uses:
        text = str(messages[0]["content"])
        expr = "".join(ch for ch in text if ch in "0123456789+-*/(). ").strip() or "17 * 23"
        return "", [ToolCall(_id(), "calculator", {"expression": expr})]
    return f"The result is {next(iter(results.values()), '?')}.", []


def dumps(o: Any) -> str:
    return json.dumps(o, ensure_ascii=False)
