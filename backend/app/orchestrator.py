"""Super-agent orchestrator: dynamic dispatch of sub-agents with budget and runaway guards.

Control flow
------------
* The main agent runs an LLM loop. Its only special tool is spawn_agent(role, task, context).
  Several spawn_agent calls in one turn run in parallel (asyncio.gather).
* Every sub-agent runs the same loop with its own messages and tools. It returns only its final
  text to the parent, truncated to limits.result_chars.
* Guards run inside spawn (depth, total agents, repeated task, token budget) and in the loop
  (hard token budget, step limit, per-sub-agent timeout, run timeout, cancel).
* A guard never raises into the model. The model gets a tool_result starting with "REFUSED" or
  "FAILED" and decides what to do. The main agent's prompt says how to react.
"""
from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from .config import Settings
from .llm import LLMClient, LLMError, LLMResponse
from .models import TERMINAL_NODE, Limits, Node, Run, now, short_id
from .prompts import COUNT_WORDS_TOOL, SPAWN_TOOL, main_system, sub_system


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def count_words(text: str) -> int:
    cjk = len(re.findall(r"[一-鿿]", text))
    words = len(re.findall(r"[A-Za-z0-9_']+", text))
    return cjk + words


class Orchestrator:
    def __init__(self, run: Run, llm: LLMClient, settings: Settings):
        self.run = run
        self.llm = llm
        self.s = settings
        self.fail_next = False  # debug switch: next sub-agent that starts fails immediately

    # ------------------------------------------------------------------ run
    async def execute(self) -> None:
        """Entry point. Runs the main agent and always leaves the run in a terminal state."""
        run = self.run
        run.started_at = now()
        self._set_run_status("running")
        main = self._new_node(None, "super-agent", run.task, "", 0, "main")
        main.system = main_system(run.limits)
        main.model = self.llm.model_for("main")
        watchdog = asyncio.create_task(self._watchdog())
        try:
            await self._execute_node(main)
            if main.status == "done":
                run.final_result = main.result
                self._set_run_status("done")
            elif main.status == "budget_exhausted":
                run.final_result = main.result
                self._set_run_status("budget_exhausted")
            else:
                run.error = main.error
                run.final_result = self._partial_result()
                self._set_run_status("failed")
        except asyncio.CancelledError:
            reason = run.stop_reason or "cancelled"
            run.final_result = self._partial_result()
            self._set_run_status(reason)
        except Exception as e:  # defensive: never leave a run in "running"
            run.error = f"{type(e).__name__}: {e}"
            run.final_result = self._partial_result()
            self._set_run_status("failed")
        finally:
            watchdog.cancel()
            run.ended_at = now()
            run.emit("run_end", {"status": run.status, "summary": run.summary()})
            run.finish()

    async def _watchdog(self) -> None:
        """Enforces the total time limit. Reads the limit every tick so live edits apply."""
        run = self.run
        while True:
            await asyncio.sleep(0.25)
            if run.started_at and time.time() - run.started_at > run.limits.total_seconds:
                run.emit("guard", {"kind": "run_timeout", "message": f"total time limit {run.limits.total_seconds}s reached"})
                run.stop("timeout")
                return

    def _set_run_status(self, status: str) -> None:
        self.run.status = status
        self.run.emit("run_status", {"status": status, "summary": self.run.summary()})

    def _partial_result(self) -> str:
        """Best-effort answer built from finished sub-agents (no LLM call)."""
        done = [n for n in self.run.nodes.values() if n.kind == "sub" and n.status == "done" and n.result]
        head = f"[Run ended early: {self.run.status}. Partial result from {len(done)} finished sub-agent(s).]"
        parts = [head] + [f"## {n.role}\n{n.result}" for n in done]
        return "\n\n".join(parts)

    # ---------------------------------------------------------------- nodes
    def _new_node(self, parent: Node | None, role: str, task: str, context: str, depth: int, kind: str,
                  step: int | None = None) -> Node:
        n = Node(id=short_id(), run_id=self.run.id, parent_id=parent.id if parent else None, role=role,
                 task=task, context=context, depth=depth, kind=kind, spawned_by_step=step)
        self.run.nodes[n.id] = n
        self.run.emit("node_created", {"node": n.summary()})
        return n

    def _set_status(self, n: Node, status: str, error: str | None = None) -> None:
        n.status = status
        if error:
            n.error = error
        if status == "running" and n.started_at is None:
            n.started_at = now()
        if status in TERMINAL_NODE and n.ended_at is None:
            n.ended_at = now()
        self.run.emit("node_status", {"node": n.summary()})

    def _can_spawn(self, n: Node) -> bool:
        return n.depth < self.run.limits.max_depth

    async def _execute_node(self, n: Node) -> None:
        """Run one agent to a terminal status. Re-raises CancelledError after recording it."""
        try:
            if n.kind == "sub":
                await asyncio.wait_for(self._loop(n), timeout=self.run.limits.sub_timeout)
            else:
                await self._loop(n)
        except asyncio.TimeoutError:
            self._set_status(n, "timeout", f"sub-agent exceeded {self.run.limits.sub_timeout}s")
        except asyncio.CancelledError:
            self._set_status(n, self.run.stop_reason or "cancelled", "cancelled before finishing")
            raise
        except LLMError as e:
            self._set_status(n, "failed", f"LLM error: {e}")
        except Exception as e:
            self._set_status(n, "failed", f"{type(e).__name__}: {e}")

    # ----------------------------------------------------------- agent loop
    async def _loop(self, n: Node) -> None:
        run, lim = self.run, self.run.limits
        self._set_status(n, "running")
        n.model = self.llm.model_for(n.kind)
        n.messages = [{"role": "user", "content": self._first_message(n)}]
        max_steps = lim.main_steps if n.kind == "main" else lim.max_steps

        for step in range(max_steps):
            if run.tokens_total >= lim.total_tokens:
                self._on_budget_exhausted(n)
                return
            last_step = step == max_steps - 1
            tools = None if last_step else self._tools_for(n)
            t0 = time.time()
            resp = await self.llm.chat(
                n.kind, n.system, n.messages, tools, max_tokens=1500 if n.kind == "main" else 700,
                meta={"role": n.role, "depth": n.depth, "node_id": n.id},
            )
            self._account(n, resp)
            n.messages.append(resp.as_assistant_message())
            rec = {
                "i": step, "type": "llm", "ts": t0, "duration": round(time.time() - t0, 3),
                "in_tokens": resp.input_tokens, "out_tokens": resp.output_tokens,
                "cost_usd": round(resp.cost_usd, 6), "text": resp.text,
                "tool_calls": [{"id": c.id, "name": c.name, "input": c.input} for c in resp.tool_calls],
            }
            n.steps.append(rec)
            run.emit("step", {"node_id": n.id, "step": rec, "run": self._totals()})

            if not resp.tool_calls:
                n.result = resp.text.strip() or "(empty reply)"
                self._set_status(n, "done")
                return

            results = await self._run_tools(n, resp, step)
            n.messages.append({"role": "user", "content": results})

        # Only reachable if the last-step reply still contained tool calls (model ignored "no tools").
        n.result = (n.steps[-1]["text"] or "").strip() or None
        self._set_status(n, "failed", f"step limit {max_steps} reached without a final answer")

    def _first_message(self, n: Node) -> str:
        if n.kind == "main":
            return n.task
        ctx = f"\n\nContext:\n{n.context}" if n.context else ""
        return f"Task: {n.task}{ctx}"

    def _tools_for(self, n: Node) -> list[dict[str, Any]]:
        if n.kind == "main":
            return [SPAWN_TOOL]
        tools = [COUNT_WORDS_TOOL]
        if self._can_spawn(n):
            tools.append(SPAWN_TOOL)
        return tools

    def _totals(self) -> dict[str, Any]:
        r = self.run
        return {"tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "tokens_total": r.tokens_total,
                "cost_usd": round(r.cost_usd, 6), "active_subagents": r.slots.active}

    def _account(self, n: Node, resp: LLMResponse) -> None:
        n.in_tokens += resp.input_tokens
        n.out_tokens += resp.output_tokens
        n.cost_usd += resp.cost_usd
        n.llm_calls += 1
        self.run.tokens_in += resp.input_tokens
        self.run.tokens_out += resp.output_tokens
        self.run.cost_usd += resp.cost_usd

    def _on_budget_exhausted(self, n: Node) -> None:
        run = self.run
        if not run.budget_hit:
            run.budget_hit = True
            run.emit("guard", {"kind": "budget_exhausted",
                               "message": f"token budget {run.limits.total_tokens} reached ({run.tokens_total} used)"})
        last_text = ""
        for s in reversed(n.steps):
            if s.get("text"):
                last_text = s["text"]
                break
        if n.kind == "main":
            n.result = self._partial_result().replace(
                f"[Run ended early: {run.status}.", "[Token budget exhausted before the final merge.")
        else:
            n.result = last_text or None
        self._set_status(n, "budget_exhausted", "token budget exhausted")

    # ---------------------------------------------------------------- tools
    async def _run_tools(self, n: Node, resp: LLMResponse, step: int) -> list[dict[str, Any]]:
        results: dict[str, str] = {}
        durations: dict[str, float] = {}
        spawn_calls = [c for c in resp.tool_calls if c.name == "spawn_agent"]

        for c in resp.tool_calls:
            if c.name == "count_words":
                results[c.id] = str(count_words(str(c.input.get("text", ""))))
                durations[c.id] = 0.0
            elif c.name != "spawn_agent":
                results[c.id] = f"ERROR: unknown tool {c.name}"
                durations[c.id] = 0.0

        if spawn_calls:
            t0 = time.time()
            outs = await self._run_children(n, spawn_calls, step)
            for c, out in zip(spawn_calls, outs):
                results[c.id] = out
                durations[c.id] = round(time.time() - t0, 3)

        blocks = []
        for c in resp.tool_calls:  # keep the model's original order
            content = results[c.id]
            blocks.append({"type": "tool_result", "tool_use_id": c.id, "content": content})
            n.steps.append({"i": step, "type": "tool_result", "ts": now(), "tool_use_id": c.id, "name": c.name,
                            "content": content, "duration": durations.get(c.id, 0.0)})
            self.run.emit("tool_result", {"node_id": n.id, "tool_use_id": c.id, "name": c.name,
                                          "preview": content[:200]})
        return blocks

    async def _run_children(self, parent: Node, calls, step: int) -> list[str]:
        """Dispatch spawn_agent calls in parallel. A waiting sub-agent gives its slot back so that
        children can run even when max_parallel is 1 (otherwise parent and child deadlock)."""
        released = False
        if parent.holds_slot:
            self.run.slots.release()
            parent.holds_slot = False
            released = True
        outs = await asyncio.gather(*[self._spawn(parent, c.input, step) for c in calls])
        if released:
            await self.run.slots.acquire()
            parent.holds_slot = True
        return list(outs)

    def _refuse(self, parent: Node, role: str, task: str, kind: str, message: str, step: int) -> str:
        """Record a blocked spawn as a visible 'rejected' node and tell the model."""
        child = self._new_node(parent, role or "?", task or "", "", parent.depth + 1, "sub", step)
        self._set_status(child, "rejected", message)
        self.run.emit("guard", {"kind": kind, "message": message, "node_id": child.id, "parent_id": parent.id})
        return f"REFUSED ({kind}): {message}"

    async def _spawn(self, parent: Node, args: dict[str, Any], step: int) -> str:
        run, lim = self.run, self.run.limits
        role = args.get("role")
        task = args.get("task")
        context = args.get("context") or ""
        if not isinstance(role, str) or not role.strip() or not isinstance(task, str) or not task.strip():
            return "ERROR: spawn_agent needs non-empty string 'role' and 'task'."
        role, task, context = role.strip()[:60], task.strip(), str(context)

        depth = parent.depth + 1
        if depth > lim.max_depth:
            return self._refuse(parent, role, task, "max_depth",
                                f"depth {depth} exceeds max depth {lim.max_depth}", step)
        if run.sub_count() >= lim.max_total_agents:
            return self._refuse(parent, role, task, "max_agents",
                                f"already dispatched {lim.max_total_agents} sub-agents", step)
        key = _norm(role) + "|" + _norm(task)
        if run.spawn_counts.get(key, 0) >= lim.max_duplicate_spawns:
            return self._refuse(parent, role, task, "loop_guard",
                                f"identical task already dispatched {run.spawn_counts[key]} times", step)
        if run.tokens_total >= lim.total_tokens * lim.spawn_cutoff:
            return self._refuse(parent, role, task, "budget",
                                f"{run.tokens_total} of {lim.total_tokens} tokens used; finish with what you have", step)
        run.spawn_counts[key] = run.spawn_counts.get(key, 0) + 1

        truncated = len(context) > lim.context_chars
        if truncated:
            context = context[: lim.context_chars] + "\n[context truncated]"
        child = self._new_node(parent, role, task, context, depth, "sub", step)
        child.system = sub_system(role, lim, self._can_spawn(child))
        child.model = self.llm.model_for("sub")
        if truncated:
            run.emit("guard", {"kind": "context_truncated", "node_id": child.id,
                               "message": f"context for {role} cut to {lim.context_chars} chars"})

        try:
            await run.slots.acquire()
        except asyncio.CancelledError:
            self._set_status(child, run.stop_reason or "cancelled", "cancelled while queued")
            raise
        child.holds_slot = True
        try:
            if self.fail_next:
                self.fail_next = False
                run.emit("guard", {"kind": "injected_failure", "node_id": child.id,
                                   "message": "debug switch: this sub-agent is forced to fail"})
                self._set_status(child, "running")
                self._set_status(child, "failed", "injected failure (debug switch)")
            else:
                await self._execute_node(child)
        finally:
            if child.holds_slot:
                run.slots.release()
                child.holds_slot = False

        return self._child_report(child)

    def _child_report(self, child: Node) -> str:
        lim = self.run.limits
        body = (child.result or "")[: lim.result_chars]
        if child.status == "done":
            return body or "(empty result)"
        head = f"FAILED ({child.status}): {child.error or 'no details'}"
        return head + (f"\nPartial output:\n{body}" if body else "")
