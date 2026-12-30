"""Local MLflow tracing for the live web chat.

One root per message, LangChain autologging for model calls, explicit catalog
and retrieval spans. No global fluent run is shared between async sessions.
Prices are estimates in RUB, never written to MLflow's USD cost fields.
"""

import asyncio
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import wraps
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import sqlite3
import time

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
_mlflow = None
_initialized = False
_code_version = {}
_turn: ContextVar = ContextVar("travel_chat_turn", default=None)
_locks: dict[str, asyncio.Lock] = {}
_SECRET_KEYS = {"authorization", "credentials", "gigachat_credentials", "api_key", "access_token",
                "refresh_token", "password", "client_secret", "secret", "cookie", "set-cookie"}


def clean(value):
    """Keep structured facts and redact credentials, including serialized JSON."""
    if is_dataclass(value):
        value = asdict(value)
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if str(k).lower() in _SECRET_KEYS else clean(v)
                for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, (Path, date, datetime, Decimal)):
        return str(value)
    if isinstance(value, str):
        for key in ("GIGACHAT_CREDENTIALS", "GIGACHAT_ACCESS_TOKEN"):
            secret = os.environ.get(key)
            if secret:
                value = value.replace(secret, "[REDACTED]")
        if value[:1] in ("{", "["):
            try:
                return json.dumps(clean(json.loads(value)), ensure_ascii=False)
            except (ValueError, RecursionError):
                pass
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def estimated_cost(usage: dict) -> dict:
    # GigaChat prompt_tokens excludes precached_prompt_tokens. Do not subtract
    # cache twice. Preserve the provider's raw counts in the native usage field.
    rates = {kind: Decimal(os.environ.get(f"TRAVEL_LLM_{kind.upper()}_RUB_PER_M", default))
             for kind, default in (("input", "65"), ("output", "65"), ("cache", "0"))}
    if any(not rate.is_finite() or rate < 0 for rate in rates.values()):
        raise ValueError("Token prices must be finite nonnegative RUB amounts")
    counts = {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0),
              "cache": usage.get("cache_read_input_tokens", 0)}
    amount = sum(Decimal(counts[k]) * rate / 1_000_000 for k, rate in rates.items())
    return {"estimated_rub": float(amount), "currency": "RUB", "is_estimate": True,
            "rates_rub_per_million": {k: float(v) for k, v in rates.items()},
            "source": os.environ.get("TRAVEL_LLM_TARIFF_SOURCE", "course-passport-65-rub-per-million"),
            "cache_accounting": "prompt_tokens_excludes_cache"}


@dataclass
class Turn:
    session_id: str
    message_id: str
    request_hash: str = ""
    answers: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    llm_calls: int = 0
    missing_usage_calls: int = 0
    root_span: object = field(default=None, repr=False)


def _process_span(span):
    # Autologging owns LLM spans. This hook enriches them, without a second span
    # or a second copy of tokenUsage on the root.
    for key, value in list(span.attributes.items()):
        span.set_attribute(key, clean({key: value})[key])
    turn = _turn.get()
    if turn and span.parent_id and str(span.status.status_code) in {"ERROR", "SpanStatusCode.ERROR"}:
        turn.errors.append({"stage": span.name, "type": "SpanError", "span_id": span.span_id,
                            "message": clean(span.status.description or "Child span failed"), "handled": True})
    if span.span_type not in ("LLM", "CHAT_MODEL"):
        return
    span.set_attributes({"mlflow.llm.provider": "gigachat",
                         "mlflow.llm.model": os.environ.get("GIGACHAT_MODEL") or "GigaChat-2"})
    usage = span.get_attribute("mlflow.chat.tokenUsage")
    if turn:
        turn.llm_calls += 1
    if not usage:
        span.set_attribute("travel.usage_status", "missing")
        if turn:
            turn.missing_usage_calls += 1
        return
    cost = estimated_cost(usage)
    span.set_attributes({"travel.usage_status": "reported", "travel.cost": cost})
    if turn:
        for key, value in usage.items():
            if isinstance(value, int):
                turn.usage[key] = turn.usage.get(key, 0) + value


def initialize() -> bool:
    global _initialized, _mlflow, _code_version
    if _initialized:
        return _mlflow is not None
    _initialized = True
    if os.environ.get("TRAVEL_MLFLOW_ENABLED", "true").lower() in {"0", "false", "no"}:
        return False
    try:
        estimated_cost({})
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        # A local SQLite-backed tracking server benefits from a single ordered
        # export worker, while the message handler remains asynchronous.
        os.environ.setdefault("MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS", "1")
        import mlflow
        import mlflow.langchain

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
        mlflow.set_experiment(os.environ.get("TRAVEL_MLFLOW_EXPERIMENT", "travel-agent-chat-live"))
        mlflow.tracing.configure(span_processors=[_process_span])
        mlflow.langchain.autolog(log_traces=True, run_tracer_inline=True)
        digest = hashlib.sha256()
        for path in sorted((ROOT / "src/travel_agent").rglob("*.py")) + [ROOT / "ui/app.py"]:
            if path.is_file():
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
        head_path = ROOT / ".git/HEAD"
        head = head_path.read_text(encoding="utf-8").strip() if head_path.is_file() else "unknown"
        _code_version = {"travel.branch": head.removeprefix("ref: refs/heads/"),
                         "travel.code_sha256": digest.hexdigest()}
        _mlflow = mlflow
        LOG.info("Live chat MLflow tracing enabled")
    except Exception:
        LOG.exception("MLflow initialization failed. Chat remains available")
    return _mlflow is not None


@contextmanager
def observe(name: str, span_type: str, inputs=None, attributes=None):
    if not _mlflow or not _turn.get():
        yield None
        return
    with _mlflow.start_span(name=name, span_type=span_type, attributes=clean(attributes or {})) as span:
        span.set_inputs(clean(inputs))
        yield span


def observed(name: str, span_type="TOOL"):
    def decorate(fn):
        signature = inspect.signature(fn)

        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not _mlflow or not _turn.get():
                return fn(*args, **kwargs)
            with observe(name, span_type, dict(signature.bind(*args, **kwargs).arguments)) as span:
                result = fn(*args, **kwargs)
                if span:
                    span.set_outputs(clean(result))
                return result
        return wrapped
    return decorate


async def invoke_llm(model, messages, *, purpose: str):
    # A scope around ainvoke also restores the caller's OTel context. LangChain
    # inline callbacks can otherwise leave an ended model span active in async
    # code, making a later SQL query or translation its child.
    with observe(purpose, "CHAIN", {"purpose": purpose}) as span:
        result = await model.ainvoke(messages)
        if span:
            if isinstance(result, dict):
                span.set_outputs({"parsed": clean(result.get("parsed")),
                                  "parsing_error": clean(result.get("parsing_error"))})
            else:
                span.set_outputs({"content": clean(result.content)})
        return result


class ObservedConnection(sqlite3.Connection):
    def execute(self, sql, parameters=(), /):
        with observe("sqlite.execute", "TOOL", {"sql": sql, "parameters": parameters},
                     {"db.system": "sqlite", "db.operation": sql.lstrip().split()[0]}) as span:
            cursor = super().execute(sql, parameters)
            if span:
                span.set_outputs({"columns": [col[0] for col in cursor.description or ()],
                                  "rowcount": cursor.rowcount})
            return cursor


def record_response(text: str):
    if turn := _turn.get():
        turn.answers.append(text)


def record_error(stage: str, error, *, handled=True):
    if turn := _turn.get():
        item = {"stage": stage, "type": type(error).__name__ if isinstance(error, BaseException) else str(error),
                "message": clean(str(error)), "handled": handled}
        if item not in turn.errors:
            turn.errors.append(item)
        if turn.root_span:
            turn.root_span.record_exception(clean(str(error)))


def snapshot(session) -> dict:
    keys = ("req", "last_options", "last_question", "last_field", "pending", "crisis", "reply_language",
            "trip_inputs", "last_change", "comparison", "hotel_change_explanation", "solo_minor",
            "paused_dialog", "paused_trip_text", "selected_card", "cancel_filter", "last_rule_verified",
            "rule_offer", "request_history", "debug")
    return {"schema_version": 1, **{key: clean(session.get(key)) for key in keys}}


def _index_path():
    return Path(os.environ.get("TRAVEL_MLFLOW_INDEX", ROOT / ".runtime/mlflow-chat/live-index.sqlite"))


def _index():
    path = _index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)
    conn.execute("CREATE TABLE IF NOT EXISTS messages (session_id TEXT, message_id TEXT, trace_id TEXT, "
                 "answers TEXT NOT NULL, input_hash TEXT NOT NULL DEFAULT '', PRIMARY KEY(session_id, message_id))")
    if "input_hash" not in {row[1] for row in conn.execute("PRAGMA table_info(messages)")}:
        conn.execute("ALTER TABLE messages ADD COLUMN input_hash TEXT NOT NULL DEFAULT ''")
        conn.commit()
    return conn


def _previous(session_id, message_id, request_hash=None):
    with closing(_index()) as conn:
        row = conn.execute("SELECT trace_id, answers, input_hash FROM messages WHERE session_id=? AND message_id=?",
                           (session_id, message_id)).fetchone()
        if row and (not request_hash or row[2] == request_hash):
            return row[:2]
        return None


def _remember(turn, trace_id):
    with closing(_index()) as conn:
        with conn:
            conn.execute("INSERT INTO messages(session_id, message_id, trace_id, answers, input_hash) VALUES (?, ?, ?, ?, ?) "
                         "ON CONFLICT(session_id, message_id) DO UPDATE SET trace_id=excluded.trace_id, "
                         "answers=excluded.answers, input_hash=excluded.input_hash WHERE messages.input_hash != excluded.input_hash",
                         (turn.session_id, turn.message_id, trace_id, json.dumps(turn.answers, ensure_ascii=False), turn.request_hash))


def chat_turn(fn):
    """A session lock isolates mutable state and makes transport retries idempotent."""
    @wraps(fn)
    async def wrapped(message):
        import chainlit as cl

        if not initialize():
            return await fn(message)
        session_id = str(cl.user_session.get("id"))
        message_id = str(message.id)
        request_hash = hashlib.sha256(message.content.encode("utf-8")).hexdigest()
        lock = _locks.setdefault(session_id, asyncio.Lock())
        queued_at = time.perf_counter()
        async with lock:
            # Deduplicate before starting a trace or making another paid call.
            try:
                previous = _previous(session_id, message_id, request_hash)
            except Exception:
                LOG.exception("Could not read chat deduplication index")
                previous = None
            if previous:
                for answer in json.loads(previous[1]):
                    await cl.Message(content=answer).send()
                return
            turn = Turn(session_id, message_id, request_hash=request_hash)
            token = _turn.set(turn)
            trace_id = None
            try:
                before = snapshot(cl.user_session)
                with _mlflow.start_span(name="chat.message", span_type="CHAIN", attributes={
                    "travel.source": "chainlit-live", "travel.schema_version": 1,
                    "travel.queue_ms": round((time.perf_counter() - queued_at) * 1000, 3),
                }) as span:
                    trace_id = span.trace_id
                    turn.root_span = span
                    cl.user_session.set("last_trace_id", trace_id)
                    _mlflow.update_current_trace(session_id=session_id, client_request_id=message_id,
                        request_preview=message.content,
                        metadata={"travel.message_id": message_id, "travel.input_sha256": request_hash, **_code_version},
                        tags={"source": "chainlit-live", "cost_currency": "RUB"})
                    span.set_inputs({"user": message.content, "state_before": before})
                    try:
                        return await fn(message)
                    except BaseException as exc:
                        record_error("chat.message", exc, handled=False)
                        raise
                    finally:
                        cost = estimated_cost(turn.usage)
                        if turn.missing_usage_calls:
                            cost["known_subtotal_rub"] = cost["estimated_rub"]
                            cost["estimated_rub"] = None
                        output = {"answers": turn.answers, "state_after": snapshot(cl.user_session),
                                  "llm_calls": turn.llm_calls, "usage": turn.usage or None,
                                  "missing_usage_calls": turn.missing_usage_calls, "cost": cost,
                                  "cost_complete": turn.missing_usage_calls == 0, "errors": turn.errors}
                        span.set_outputs(clean(output))
                        span.set_attributes({"travel.llm_calls": turn.llm_calls,
                            "travel.missing_usage_calls": turn.missing_usage_calls,
                            "travel.cost.estimated_rub": cost["estimated_rub"],
                            "travel.cost.complete": turn.missing_usage_calls == 0,
                            "travel.error_count": len(turn.errors)})
                        _mlflow.update_current_trace(response_preview="\n\n".join(turn.answers), tags={
                            "estimated_cost_rub": str(cost["estimated_rub"]) if cost["estimated_rub"] is not None else "unknown",
                            "cost_complete": str(turn.missing_usage_calls == 0).lower(),
                            "handled_errors": str(sum(e["handled"] for e in turn.errors)),
                        })
                        if turn.errors:
                            span.set_status("ERROR")
            finally:
                if trace_id and turn.answers:
                    try:
                        _remember(turn, trace_id)
                    except Exception:
                        LOG.exception("Could not save chat deduplication receipt")
                _turn.reset(token)
    return wrapped


def end_session(session_id):
    # Chainlit invokes this after the message handler has completed.
    _locks.pop(str(session_id), None)
