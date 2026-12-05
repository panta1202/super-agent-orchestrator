"""LLM client wrapper.

One interface over three protocols (anthropic, openai, mock). Every call records
input tokens, output tokens and cost. Concurrent calls are capped by a semaphore.

Messages use the Anthropic content-block shape internally:
  {"role": "user" | "assistant", "content": str | [blocks]}
  blocks: text / tool_use {id,name,input} / tool_result {tool_use_id,content}
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def as_assistant_message(self) -> dict[str, Any]:
        blocks: list[dict[str, Any]] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        for c in self.tool_calls:
            blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
        return {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}


class LLMError(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 chars per token) used by the mock backend."""
    return max(1, len(text) // 4)


class LLMClient:
    def __init__(self, settings: Settings, mock_handler=None):
        self.s = settings
        self._sem = asyncio.Semaphore(max(1, settings.max_concurrency))
        self._http: httpx.AsyncClient | None = None
        self._mock_handler = mock_handler
        self.in_flight = 0
        self.peak_in_flight = 0

    # -- public -----------------------------------------------------------
    def model_for(self, kind: str) -> str:
        return self.s.main_model if kind == "main" else self.s.sub_model

    def cost(self, kind: str, tin: int, tout: int) -> float:
        if kind == "main":
            pin, pout = self.s.price_main_in, self.s.price_main_out
        else:
            pin, pout = self.s.price_sub_in, self.s.price_sub_out
        return (tin * pin + tout * pout) / 1_000_000

    async def chat(
        self,
        kind: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        meta: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """kind is 'main' or 'sub'. meta is passed to the mock handler only."""
        async with self._sem:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                proto = self.s.protocol
                if proto == "mock":
                    resp = await self._chat_mock(kind, system, messages, tools or [], meta or {})
                elif proto == "anthropic":
                    resp = await self._chat_anthropic(kind, system, messages, tools or [], max_tokens)
                elif proto == "openai":
                    resp = await self._chat_openai(kind, system, messages, tools or [], max_tokens)
                else:
                    raise LLMError(f"unknown LLM_PROTOCOL: {proto}")
            finally:
                self.in_flight -= 1
        resp.model = self.model_for(kind)
        resp.cost_usd = self.cost(kind, resp.input_tokens, resp.output_tokens)
        return resp

    async def aclose(self) -> None:
        if self._http:
            await self._http.aclose()

    # -- http -------------------------------------------------------------
    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0))
        return self._http

    async def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(3):
            try:
                r = await self._client().post(url, headers=headers, json=body)
                if r.status_code in (429, 500, 502, 503, 529):
                    last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code >= 400:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                return r.json()
            except httpx.HTTPError as e:
                last = e
                await asyncio.sleep(1.0 * (attempt + 1))
        raise LLMError(f"request failed after retries: {last}")

    # -- anthropic --------------------------------------------------------
    async def _chat_anthropic(self, kind, system, messages, tools, max_tokens) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model_for(kind),
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            body["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                for t in tools
            ]
        url = self.s.base_url.rstrip("/") + "/v1/messages"
        headers = {
            "x-api-key": self.s.api_key,
            "authorization": f"Bearer {self.s.api_key}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = await self._post(url, headers, body)
        text_parts, calls = [], []
        for b in data.get("content", []):
            if b.get("type") == "text":
                text_parts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append(ToolCall(b["id"], b["name"], b.get("input") or {}))
        u = data.get("usage", {})
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            input_tokens=int(u.get("input_tokens", 0)),
            output_tokens=int(u.get("output_tokens", 0)),
        )

    # -- openai-compatible ------------------------------------------------
    @staticmethod
    def _to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "assistant":
                text = "".join(b.get("text", "") for b in c if b["type"] == "text")
                calls = [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
                    }
                    for b in c
                    if b["type"] == "tool_use"
                ]
                msg: dict[str, Any] = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                for b in c:
                    if b["type"] == "tool_result":
                        out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])})
                    elif b["type"] == "text":
                        out.append({"role": "user", "content": b["text"]})
        return out

    async def _chat_openai(self, kind, system, messages, tools, max_tokens) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model_for(kind),
            "max_tokens": max_tokens,
            "messages": self._to_openai_messages(system, messages),
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
                }
                for t in tools
            ]
        url = self.s.base_url.rstrip("/") + "/chat/completions"
        headers = {"authorization": f"Bearer {self.s.api_key}", "content-type": "application/json"}
        data = await self._post(url, headers, body)
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc["id"], tc["function"]["name"], args))
        u = data.get("usage", {})
        return LLMResponse(
            text=msg.get("content") or "",
            tool_calls=calls,
            input_tokens=int(u.get("prompt_tokens", 0)),
            output_tokens=int(u.get("completion_tokens", 0)),
        )

    # -- mock -------------------------------------------------------------
    async def _chat_mock(self, kind, system, messages, tools, meta) -> LLMResponse:
        from .mock_llm import mock_respond

        handler = self._mock_handler or mock_respond
        await asyncio.sleep(meta.get("latency", float(os.getenv("MOCK_LATENCY", "0.8"))))
        text, calls = handler(kind, system, messages, tools, meta)
        tin = estimate_tokens(system + json.dumps(messages, ensure_ascii=False))
        tout = estimate_tokens(text + json.dumps([c.input for c in calls]))
        return LLMResponse(text=text, tool_calls=calls, input_tokens=tin, output_tokens=tout)
