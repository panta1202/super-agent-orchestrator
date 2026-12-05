"""Data model for runs and agent nodes, plus the per-run event stream."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

TERMINAL_NODE = {"done", "failed", "timeout", "cancelled", "budget_exhausted", "rejected"}


def now() -> float:
    return time.time()


def short_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class Limits:
    total_tokens: int = 60000
    total_seconds: float = 240.0
    max_depth: int = 2
    max_parallel: int = 4
    max_steps: int = 6
    main_steps: int = 12  # step limit for the main agent
    max_total_agents: int = 12
    sub_timeout: float = 90.0
    context_chars: int = 4000  # max context the main agent may pass to a sub-agent
    result_chars: int = 3000  # max result a sub-agent may return to its parent
    spawn_cutoff: float = 0.8  # stop spawning once this fraction of the token budget is used
    max_duplicate_spawns: int = 2  # same (role, task) may be dispatched at most this many times

    def update(self, patch: dict[str, Any]) -> None:
        """Apply a validated partial update (used by the live debug panel)."""
        ints = {"total_tokens": 1, "max_depth": 0, "max_parallel": 1, "max_steps": 1, "max_total_agents": 1}
        floats = {"total_seconds": 1.0, "sub_timeout": 1.0}
        for k, v in patch.items():
            if v is None:
                continue
            if k in ints:
                n = int(v)
                if n < ints[k]:
                    raise ValueError(f"{k} must be >= {ints[k]}")
                setattr(self, k, n)
            elif k in floats:
                f = float(v)
                if f < floats[k]:
                    raise ValueError(f"{k} must be >= {floats[k]}")
                setattr(self, k, f)
            else:
                raise ValueError(f"unknown limit: {k}")


class Slots:
    """Counting limiter for concurrently active sub-agents. The limit can change live."""

    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0
        self.peak = 0
        self._waiters: deque[asyncio.Future] = deque()

    async def acquire(self) -> None:
        while self.active >= self.limit:
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            except BaseException:
                if fut in self._waiters:
                    self._waiters.remove(fut)
                raise
        self.active += 1
        self.peak = max(self.peak, self.active)

    def release(self) -> None:
        self.active -= 1
        self._wake()

    def set_limit(self, limit: int) -> None:
        self.limit = limit
        self._wake()

    def _wake(self) -> None:
        while self._waiters:
            fut = self._waiters.popleft()
            if not fut.done():
                fut.set_result(None)


@dataclass
class Node:
    id: str
    run_id: str
    parent_id: str | None
    role: str
    task: str
    context: str
    depth: int
    kind: str  # "main" | "sub"
    status: str = "pending"
    system: str = ""
    created_at: float = field(default_factory=now)
    started_at: float | None = None
    ended_at: float | None = None
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    result: str | None = None
    error: str | None = None
    spawned_by_step: int | None = None
    model: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    holds_slot: bool = False

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("steps")
        d.pop("messages")
        d.pop("holds_slot")
        d.pop("system")
        d["context_chars"] = len(self.context)
        d["step_count"] = len(self.steps)
        d["result_preview"] = (self.result or "")[:200]
        d.pop("result")
        d.pop("context")
        d["task_preview"] = self.task[:160]
        d.pop("task")
        return d

    def detail(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("holds_slot")
        return d


class Run:
    def __init__(self, task: str, limits: Limits, trace_dir: Path | None = None):
        self.id = short_id()
        self.task = task
        self.limits = limits
        self.status = "created"
        self.created_at = now()
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.nodes: dict[str, Node] = {}
        self.slots = Slots(limits.max_parallel)
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.final_result: str | None = None
        self.error: str | None = None
        self.stop_reason: str | None = None  # "cancelled" | "timeout"
        self.budget_hit = False
        self.spawn_counts: dict[str, int] = {}
        self.work: asyncio.Task | None = None
        self.events: list[dict[str, Any]] = []
        self.finished = False
        self._waiters: list[asyncio.Future] = []
        self._trace_path: Path | None = None
        if trace_dir:
            trace_dir.mkdir(parents=True, exist_ok=True)
            self._trace_path = trace_dir / f"{self.id}.jsonl"

    # -- accounting -------------------------------------------------------
    @property
    def tokens_total(self) -> int:
        return self.tokens_in + self.tokens_out

    def stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
        if self.work and not self.work.done():
            self.work.cancel()

    def sub_count(self) -> int:
        return sum(1 for n in self.nodes.values() if n.kind == "sub" and n.status != "rejected")

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for n in self.nodes.values():
            counts[n.status] = counts.get(n.status, 0) + 1
        return {
            "id": self.id,
            "task": self.task,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_total": self.tokens_total,
            "cost_usd": round(self.cost_usd, 6),
            "limits": asdict(self.limits),
            "node_counts": counts,
            "active_subagents": self.slots.active,
            "peak_subagents": self.slots.peak,
            "budget_hit": self.budget_hit,
            "final_result": self.final_result,
            "error": self.error,
        }

    # -- events -----------------------------------------------------------
    def emit(self, type_: str, data: dict[str, Any]) -> None:
        ev = {"seq": len(self.events) + 1, "type": type_, "ts": now(), "data": data}
        self.events.append(ev)
        if self._trace_path:
            with self._trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        for fut in self._waiters:
            if not fut.done():
                fut.set_result(None)
        self._waiters.clear()

    def finish(self) -> None:
        self.finished = True
        for fut in self._waiters:
            if not fut.done():
                fut.set_result(None)
        self._waiters.clear()

    async def stream(self, after: int = 0) -> AsyncIterator[dict[str, Any]]:
        """Replay events after `after` (a seq number), then follow live until the run ends."""
        i = max(0, after)
        while True:
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.finished:
                return
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            finally:
                if fut in self._waiters:
                    self._waiters.remove(fut)
