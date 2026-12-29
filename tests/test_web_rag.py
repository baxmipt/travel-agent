import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from travel_agent.agent import web_rag
from travel_agent.agent.schemas import AgentAnswer
from travel_agent.agent.semantic import SELECT, VERIFY


def test_web_rules_preserves_exp2_calls_and_token_usage(monkeypatch):
    async def run():
        rules = web_rag.WebRules()
        monkeypatch.setattr(rules, "_client", AsyncMock(return_value=object()))
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(
            content="RULE", usage_metadata={"input_tokens": 30, "output_tokens": 2},
        )))

        async def exp2(question, search, generate, rank):
            assert question == "Почему нужен багаж?"
            assert await generate(question, "точный пункт", SELECT) == "RULE"
            assert await generate(question, "точный пункт", VERIFY) == "RULE"
            return AgentAnswer("info", decision_rationale="проверенный ответ"), "verified"

        monkeypatch.setattr(web_rag, "answer_with_support", exp2)
        answer, status, spent = await rules.answer("Почему нужен багаж?", model, 100)
        assert status == "verified" and answer.decision_rationale == "проверенный ответ"
        assert spent == 164
        calls = model.ainvoke.call_args_list
        assert [c.args[0][0][1] for c in calls] == [SELECT, VERIFY]
        assert calls[0].args[0][1] == ("human", '{"вопрос": "Почему нужен багаж?", "выдержки": "точный пункт"}')
    asyncio.run(run())


def test_mcp_scope_is_owned_by_one_task_and_close_drains_request(monkeypatch):
    async def run():
        entered, released, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        owners = []

        class FakeClient:
            def __init__(self, _):
                pass

            async def __aenter__(self):
                owners.append(asyncio.current_task())
                return self

            async def __aexit__(self, *exc):
                assert asyncio.current_task() is owners[0]
                closed.set()

        async def exp2(*args):
            entered.set()
            await released.wait()
            return AgentAnswer("info"), "no_answer"

        monkeypatch.setattr(web_rag, "Client", FakeClient)
        monkeypatch.setattr(web_rag, "knowledge_base_parameters", lambda _: None)
        monkeypatch.setattr(web_rag, "answer_with_support", exp2)
        rules = web_rag.WebRules()
        request = asyncio.create_task(rules.answer("вопрос", None))
        await entered.wait()
        shutdown = asyncio.create_task(rules.close())
        await asyncio.sleep(0)
        assert not closed.is_set()
        released.set()
        await request
        await shutdown
        assert closed.is_set() and rules._owner is None
    asyncio.run(run())
