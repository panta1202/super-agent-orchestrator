"""HTTP API. Start with: uvicorn app.main:app --port 8000"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from .config import ROOT, Settings, get_settings
from .llm import LLMClient, LLMError
from .models import Limits, Run
from .orchestrator import Orchestrator


class CreateRun(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    total_tokens: int | None = Field(default=None, ge=1000)
    total_seconds: float | None = Field(default=None, ge=1)
    max_depth: int | None = Field(default=None, ge=0, le=5)
    max_parallel: int | None = Field(default=None, ge=1, le=16)
    max_total_agents: int | None = Field(default=None, ge=1, le=50)
    sub_timeout: float | None = Field(default=None, ge=1)


class LimitsPatch(BaseModel):
    total_tokens: int | None = Field(default=None, ge=1)
    total_seconds: float | None = Field(default=None, ge=1)
    max_depth: int | None = Field(default=None, ge=0, le=5)
    max_parallel: int | None = Field(default=None, ge=1, le=16)
    max_total_agents: int | None = Field(default=None, ge=1, le=50)
    sub_timeout: float | None = Field(default=None, ge=1)


class FailNext(BaseModel):
    enabled: bool = True


class PrepPrompt(BaseModel):
    prompt: str = Field(default="Say hello in one short sentence.", max_length=2000)
    kind: str = "sub"


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    s = settings or get_settings()
    client = llm or LLMClient(s)
    runs: dict[str, Run] = {}
    orchestrators: dict[str, Orchestrator] = {}
    trace_dir = ROOT / "backend" / "data" / "traces"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for r in runs.values():
            r.stop("cancelled")
        await client.aclose()

    app = FastAPI(title="Super-agent orchestrator", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])
    app.state.runs = runs
    app.state.llm = client

    def get_run(run_id: str) -> Run:
        r = runs.get(run_id)
        if not r:
            raise HTTPException(404, "run not found")
        return r

    # ---------------------------------------------------------- prep
    @app.get("/health")
    async def health():
        return {"status": "ok", "protocol": s.protocol, "main_model": s.main_model, "sub_model": s.sub_model}

    @app.get("/api/stream/ticks")
    async def ticks():
        """Pushes {seq, ts} once per second with an increasing sequence number."""
        async def gen():
            seq = 0
            import time
            while True:
                seq += 1
                yield {"event": "tick", "id": str(seq), "data": json.dumps({"seq": seq, "ts": time.time()})}
                await asyncio.sleep(1)
        return EventSourceResponse(gen())

    @app.post("/api/prep/llm-call")
    async def prep_llm_call(body: PrepPrompt):
        """One successful LLM call. Returns the answer plus input/output tokens and cost."""
        kind = "main" if body.kind == "main" else "sub"
        try:
            r = await client.chat(kind, "You are a helpful assistant. Answer briefly.",
                                  [{"role": "user", "content": body.prompt}], max_tokens=200)
        except LLMError as e:
            raise HTTPException(502, str(e))
        return {"text": r.text, "model": r.model, "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens, "cost_usd": round(r.cost_usd, 8)}

    @app.post("/api/prep/tool-roundtrip")
    async def prep_tool_roundtrip(body: PrepPrompt):
        """Model calls a calculator tool we define, we return the result, the model answers."""
        tool = {"name": "calculator", "description": "Evaluate an arithmetic expression like '17 * 23'.",
                "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}},
                                 "required": ["expression"]}}
        prompt = body.prompt if body.prompt and "Say hello" not in body.prompt else "What is 17 * 23? Use the tool."
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        trace, tin, tout, cost = [], 0, 0, 0.0
        try:
            for _ in range(4):
                r = await client.chat("sub", "Use the calculator tool for any arithmetic.", msgs, [tool], max_tokens=300)
                tin, tout, cost = tin + r.input_tokens, tout + r.output_tokens, cost + r.cost_usd
                msgs.append(r.as_assistant_message())
                if not r.tool_calls:
                    return {"answer": r.text, "trace": trace, "input_tokens": tin, "output_tokens": tout,
                            "cost_usd": round(cost, 8)}
                results = []
                for c in r.tool_calls:
                    out = _calc(str(c.input.get("expression", "")))
                    trace.append({"tool": c.name, "input": c.input, "output": out})
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
                msgs.append({"role": "user", "content": results})
        except LLMError as e:
            raise HTTPException(502, str(e))
        raise HTTPException(500, "tool round trip did not finish")

    # ---------------------------------------------------------- runs
    @app.post("/api/runs", status_code=201)
    async def create_run(body: CreateRun):
        limits = Limits(
            total_tokens=body.total_tokens or s.total_token_budget,
            total_seconds=body.total_seconds or s.total_seconds,
            max_depth=s.max_depth if body.max_depth is None else body.max_depth,
            max_parallel=body.max_parallel or s.max_parallel_agents,
            max_steps=s.max_steps_per_agent,
            max_total_agents=body.max_total_agents or s.max_total_agents,
            sub_timeout=body.sub_timeout or 90.0,
        )
        run = Run(body.task.strip(), limits, trace_dir)
        orch = Orchestrator(run, client, s)
        runs[run.id] = run
        orchestrators[run.id] = orch
        run.work = asyncio.create_task(orch.execute())
        return run.summary()

    @app.get("/api/runs")
    async def list_runs():
        return [r.summary() for r in sorted(runs.values(), key=lambda r: -r.created_at)]

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str):
        r = get_run(run_id)
        return {**r.summary(), "nodes": [n.summary() for n in r.nodes.values()]}

    @app.get("/api/runs/{run_id}/nodes/{node_id}")
    async def node_detail(run_id: str, node_id: str):
        r = get_run(run_id)
        n = r.nodes.get(node_id)
        if not n:
            raise HTTPException(404, "node not found")
        return n.detail()

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, after: int = 0):
        r = get_run(run_id)

        async def gen():
            async for ev in r.stream(after):
                yield {"event": ev["type"], "id": str(ev["seq"]), "data": json.dumps(ev, ensure_ascii=False)}
        return EventSourceResponse(gen())

    @app.patch("/api/runs/{run_id}/limits")
    async def patch_limits(run_id: str, body: LimitsPatch):
        r = get_run(run_id)
        patch = body.model_dump(exclude_none=True)
        try:
            r.limits.update(patch)
        except ValueError as e:
            raise HTTPException(422, str(e))
        r.slots.set_limit(r.limits.max_parallel)
        r.emit("limits", {"limits": asdict(r.limits), "patch": patch})
        return asdict(r.limits)

    @app.post("/api/runs/{run_id}/fail-next")
    async def fail_next(run_id: str, body: FailNext):
        get_run(run_id)
        orchestrators[run_id].fail_next = body.enabled
        runs[run_id].emit("debug", {"fail_next": body.enabled})
        return {"fail_next": body.enabled}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id: str):
        r = get_run(run_id)
        if r.finished:
            return r.summary()
        r.emit("guard", {"kind": "cancel", "message": "run cancelled by user"})
        r.stop("cancelled")
        return r.summary()

    return app


def _calc(expr: str) -> str:
    allowed = set("0123456789+-*/(). %")
    if not expr or any(ch not in allowed for ch in expr):
        return "ERROR: unsupported expression"
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - input restricted above
    except Exception as e:
        return f"ERROR: {e}"


app = create_app()
