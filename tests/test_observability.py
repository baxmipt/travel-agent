from copy import deepcopy
from decimal import Decimal

from travel_agent.agent import observability as obs


def test_cost_uses_reported_uncached_tokens_and_explicit_cache_rate(monkeypatch):
    monkeypatch.setenv("TRAVEL_LLM_INPUT_RUB_PER_M", "65")
    monkeypatch.setenv("TRAVEL_LLM_OUTPUT_RUB_PER_M", "130")
    monkeypatch.setenv("TRAVEL_LLM_CACHE_RUB_PER_M", "5")
    cost = obs.estimated_cost({"input_tokens": 1000, "output_tokens": 200,
                               "cache_read_input_tokens": 800})
    assert Decimal(str(cost["estimated_rub"])) == Decimal("0.095")
    assert cost["currency"] == "RUB" and cost["is_estimate"]


def test_snapshot_is_detached_from_mutating_session():
    class Session:
        def __init__(self):
            self.values = {"req": {"budget_rub": 120000}, "pending": ("raise", 150000)}

        def get(self, key):
            return self.values.get(key)

    session = Session()
    before = obs.snapshot(session)
    saved = deepcopy(before)
    session.values["req"]["budget_rub"] = 150000
    assert before == saved
    assert obs.snapshot(session)["req"]["budget_rub"] == 150000


def test_secrets_redacted_in_nested_objects_and_serialized_json(monkeypatch):
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "synthetic-secret-value")
    safe = obs.clean({"credentials": "dont-log", "usage": {"total_tokens": 22},
                      "nested": '{"access_token":"dont-log"}',
                      "error": "credential synthetic-secret-value invalid"})
    assert "dont-log" not in str(safe) and "synthetic-secret-value" not in str(safe)
    assert safe["usage"]["total_tokens"] == 22


def test_completed_message_receipt_survives_reopen_and_is_unique(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAVEL_MLFLOW_INDEX", str(tmp_path / "index.sqlite"))
    turn = obs.Turn("session-1", "message-1", answers=["answer"])
    obs._remember(turn, "trace-1")
    obs._remember(turn, "trace-duplicate")
    assert obs._previous("session-1", "message-1") == ("trace-1", '["answer"]')
    assert obs._previous("session-2", "message-1") is None


def test_edited_message_is_a_new_revision_but_repeated_delivery_is_not(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAVEL_MLFLOW_INDEX", str(tmp_path / "index.sqlite"))
    original = obs.Turn("session", "message", request_hash="hash-original", answers=["original"])
    obs._remember(original, "trace-original")
    assert obs._previous("session", "message", "hash-original")[0] == "trace-original"
    assert obs._previous("session", "message", "hash-edited") is None
    edited = obs.Turn("session", "message", request_hash="hash-edited", answers=["edited"])
    obs._remember(edited, "trace-edited")
    assert obs._previous("session", "message", "hash-edited") == ("trace-edited", '["edited"]')
