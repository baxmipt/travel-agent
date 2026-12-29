"""Check async tracing, duplicate deliveries and errors against local MLflow.

Uses a synthetic LangChain model, never calls GigaChat. Run with the UI Python.
Sends 103 unique messages and 10 duplicates into a separate experiment.
"""

import asyncio
from collections import Counter
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from uuid import uuid4

os.environ["TRAVEL_MLFLOW_EXPERIMENT"] = "travel-agent-telemetry-synthetic-tests"
CHECK_DIR = Path(".runtime/mlflow-telemetry-check")
CHECK_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TRAVEL_MLFLOW_INDEX"] = str(CHECK_DIR / "synthetic-index.sqlite")

import chainlit as cl
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from travel_agent.agent import observability as obs
from travel_agent.db.tools import search_free_request, _connect
from travel_agent.db.build import DB_PATH

HERE = CHECK_DIR
stamp = uuid4().hex
current = ContextVar("synthetic_session")
sessions = {}
sent = Counter()
calls = Counter()


class Session:
    def get(self, key):
        return sessions[current.get()].get(key)

    def set(self, key, value):
        sessions[current.get()][key] = value


class Message:
    def __init__(self, content):
        self.content = content

    async def send(self):
        sent[current.get()] += 1


class SyntheticModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "synthetic-test-only"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        text = messages[-1].content
        calls[current.get()] += 1
        await asyncio.sleep(.035)
        if text == "provider-error":
            raise RuntimeError("synthetic provider failure")
        usage = None if text == "missing-usage" else {
            "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
            "input_token_details": {"cache_read": 3}}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="synthetic answer", usage_metadata=usage))])


cl.user_session = Session()
cl.Message = Message
assert obs.initialize()
model = SyntheticModel()


@obs.chat_turn
async def handler(message):
    obs._mlflow.update_current_trace(tags={"source": "synthetic-telemetry-test"})
    cl.user_session.set("req", {"budget_rub": 100000 + len(message.content)})
    try:
        result = await obs.invoke_llm(model, [HumanMessage(content=message.content)], purpose="synthetic.model")
        if message.content == "sql-error":
            conn = _connect(DB_PATH)
            try:
                conn.execute("SELECT synthetic_missing_column FROM hotels")
            finally:
                conn.close()
        else:
            search_free_request(destination="AER", origin_city="Moscow", nights=7,
                                travelers_count=1, budget_rub=100000, flight_needed=True)
        answer = result.content
    except Exception as error:
        obs.record_error("synthetic-failure", error)
        answer = "synthetic fallback"
    obs.record_response(answer)
    await Message(content=answer).send()


async def deliver(sid, mid, content):
    token = current.set(sid)
    try:
        await handler(SimpleNamespace(id=mid, content=content))
    finally:
        current.reset(token)


async def main():
    work = []
    for session in range(10):
        sid = f"synthetic-{stamp}-{session}"
        sessions[sid] = {"id": sid, "req": {}}
        for number in range(10):
            work.append(deliver(sid, f"m-{number}", f"session {session} message {number}"))
        work.append(deliver(sid, "m-0", f"session {session} message 0"))
    await asyncio.gather(*work)
    for content in ("provider-error", "sql-error", "missing-usage"):
        sid = f"synthetic-{stamp}-{content}"
        sessions[sid] = {"id": sid, "req": {}}
        await deliver(sid, "failure-check", content)
    assert sum(calls.values()) == 103, calls
    assert sum(sent.values()) == 113, sent


asyncio.run(main())
obs._mlflow.flush_trace_async_logging()
with sqlite3.connect(os.environ["TRAVEL_MLFLOW_INDEX"]) as conn:
    receipts = conn.execute("SELECT session_id, message_id, trace_id FROM messages WHERE session_id LIKE ?",
                            (f"synthetic-{stamp}-%",)).fetchall()
assert len(receipts) == 103 and len({row[2] for row in receipts}) == 103
deadline = time.monotonic() + 60
errors, incomplete = [], []
for sid, mid, trace_id in receipts:
    assert time.monotonic() < deadline, "readback deadline"
    trace = obs._mlflow.get_trace(trace_id)
    assert trace is not None, trace_id
    roots = [s for s in trace.data.spans if s.parent_id is None]
    assert len(roots) == 1, trace_id
    root = roots[0]
    assert trace.info.trace_metadata["mlflow.trace.session"] == sid
    assert trace.info.trace_metadata["travel.message_id"] == mid
    spans = {s.span_id: s for s in trace.data.spans}
    for span in trace.data.spans:
        assert root.start_time_ns <= span.start_time_ns <= span.end_time_ns <= root.end_time_ns, span.name
        if span.parent_id:
            parent = spans[span.parent_id]
            assert parent.start_time_ns <= span.start_time_ns <= span.end_time_ns <= parent.end_time_ns, (span.name, parent.name)
    llms = [s for s in trace.data.spans if s.span_type == "CHAT_MODEL"]
    assert len(llms) == root.outputs["llm_calls"] == 1
    assert root.inputs["state_before"]["schema_version"] == 1
    assert root.outputs["state_after"]["req"]["budget_rub"] > 100000
    assert root.outputs["cost"]["currency"] == "RUB"
    if sid.endswith(("provider-error", "sql-error")):
        assert str(trace.info.state) == "ERROR", (sid, trace.info.state)
        assert root.outputs["errors"]
        errors.append(trace_id)
    if sid.endswith(("provider-error", "missing-usage")):
        assert root.outputs["missing_usage_calls"] == 1
        assert not root.outputs["cost_complete"]
        assert root.outputs["cost"]["estimated_rub"] is None
        incomplete.append(trace_id)
    else:
        assert root.outputs["usage"]["input_tokens"] == 10
        assert root.outputs["usage"]["output_tokens"] == 2
        assert root.outputs["cost"]["estimated_rub"] == .00078
report = {"unique_messages": 103, "duplicate_deliveries": 10, "llm_calls": sum(calls.values()),
          "persisted_traces": len(receipts), "parent_and_timing_checks": "passed", "error_traces": errors,
          "missing_usage_checks": incomplete, "sessions": len(sessions)}
(HERE / "synthetic-verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report), flush=True)
