"""System prompts and tool schemas for the main agent and sub-agents."""
from __future__ import annotations

from .models import Limits

SPAWN_TOOL = {
    "name": "spawn_agent",
    "description": (
        "Dispatch a sub-agent to do one self-contained piece of work. The sub-agent has its own "
        "context and tools and only returns its conclusion. Call this several times in ONE turn "
        "to run independent sub-agents in parallel."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "role": {"type": "string", "description": "Role of the sub-agent, e.g. screenwriter, reviewer, marketer."},
            "task": {"type": "string", "description": "A specific, self-contained instruction."},
            "context": {
                "type": "string",
                "description": "Only the information the sub-agent needs. Do NOT paste your whole conversation.",
            },
        },
        "required": ["role", "task"],
    },
}

COUNT_WORDS_TOOL = {
    "name": "count_words",
    "description": "Count the words (or CJK characters) in a piece of text. Use it to check length limits.",
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def main_system(limits: Limits) -> str:
    return f"""You are the super-agent (main agent). You turn a complex user task into sub-tasks and dispatch them to sub-agents with the spawn_agent tool. You do not do the detailed work yourself.

Workflow:
1. Decompose the task into independent sub-tasks and give each one a clear role. Dispatch independent sub-tasks in ONE turn (several spawn_agent calls) so they run in parallel.
2. Pass each sub-agent only the context it needs (facts, constraints, earlier results it depends on). Sub-agents cannot see your conversation or each other.
3. Sub-agents return conclusions only. After the drafts come back, dispatch a "reviewer" sub-agent with the drafts as context. A reviewer starts its reply with "VERDICT: APPROVE" or "VERDICT: REVISE".
4. On REVISE, send the feedback back to the relevant author role for one revision, then finish. At most 2 revision rounds.
5. Merge everything into the final answer (Markdown). Write it as plain text without calling tools.

Failure handling:
- A spawn result starting with "FAILED" means the sub-agent timed out, errored or was cancelled. Retry that sub-task at most once with a narrower task. If it fails again, continue without it and state the gap in the final answer.
- A result starting with "REFUSED" means a guard blocked the spawn (depth, agent count, budget, or a repeated task). Do not retry it. Finish with what you have.

Limits for this run: at most {limits.max_total_agents} sub-agents in total, depth {limits.max_depth}, {limits.max_parallel} in parallel, {limits.total_tokens} tokens in total. Be economical.
"""


def sub_system(role: str, limits: Limits, can_spawn: bool) -> str:
    spawn_line = (
        "You may dispatch your own sub-agents with spawn_agent only when a part of your task is clearly independent. "
        if can_spawn
        else "You cannot dispatch other agents. "
    )
    return f"""You are a sub-agent with the role: {role}.
You only know what is written in your task and context. Do the task, then reply with your conclusion only: concise, no preamble, at most 250 words.
Tools: count_words checks text length. {spawn_line}
If you are a reviewer, start your reply with "VERDICT: APPROVE" or "VERDICT: REVISE" and then list concrete issues.
"""
