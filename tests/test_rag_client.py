"""Проверки протокола UI с локальным процессом без Chainlit и GigaChat."""

import asyncio
import sys

import pytest

from ui import rag_client
from ui.rag_client import RagClient


@pytest.fixture
def workers(monkeypatch):
    processes = []
    start = asyncio.create_subprocess_exec
    script = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if request["query"] == "eof":
        break
    if request["query"] == "error":
        print('{"error":"private details"}')
        continue
    print(json.dumps({"answer": request, "steps": [], "spent_tokens": request["spent_tokens"]},
                     ensure_ascii=False))
"""

    async def spawn(*args, **kwargs):
        assert args[-1] == "travel_agent.agent.web_rag"
        process = await start(sys.executable, "-B", "-X", "utf8", "-u", "-c", script, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return processes


def test_parallel_requests_keep_their_own_question_and_budget(workers):
    async def run():
        client = RagClient()
        try:
            assert not workers
            turns = [("Когда?\nГде?", 18), ("Как?", 0)]
            replies = await asyncio.gather(*(client.ask(q, n) for q, n in turns))
            for reply, (query, tokens) in zip(replies, turns):
                assert reply["answer"] == {"query": query, "spent_tokens": tokens}
            assert len(workers) == 1
        finally:
            await client.close()
        assert workers[0].returncode == 0

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["error", "eof", "timeout", "cancel"])
def test_failed_turn_cannot_leak_into_next_chat(workers, failure, monkeypatch):
    async def run():
        client = RagClient()
        try:
            await client.ask("Первый")
            if failure in ("timeout", "cancel"):
                # Имитируем задержку на чтении, когда запрос уже отправлен.
                reading = asyncio.Event()

                async def wait_forever():
                    reading.set()
                    await asyncio.Future()

                monkeypatch.setattr(workers[0].stdout, "readline", wait_forever)
            with monkeypatch.context() as patch:
                if failure == "timeout":
                    patch.setattr(rag_client, "REQUEST_TIMEOUT", 0.1)
                task = asyncio.create_task(client.ask(failure))
                if failure == "cancel":
                    await asyncio.wait_for(reading.wait(), timeout=3)
                    task.cancel()
                error = asyncio.CancelledError if failure == "cancel" else RuntimeError
                with pytest.raises(error) as caught:
                    await task
                assert "private details" not in str(caught.value)
            assert workers[0].returncode is not None
            assert (await client.ask("Другой"))["answer"]["query"] == "Другой"
        finally:
            await client.close()

    asyncio.run(run())
