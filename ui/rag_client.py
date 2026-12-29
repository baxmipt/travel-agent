"""Chainlit использует MCP 1.x, поэтому RAG с MCP 2.x работает в своём окружении."""

import asyncio
import json
import os
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUEST_TIMEOUT = 150


class RagClient:
    """Один процесс на сервер, один запрос за раз. Состояние диалога хранит UI."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._worker: asyncio.subprocess.Process | None = None

    async def ask(self, query: str, spent_tokens: int = 0) -> dict:
        payload = json.dumps({"query": query, "spent_tokens": spent_tokens}, ensure_ascii=False)
        async with self._lock:
            try:
                async with asyncio.timeout(REQUEST_TIMEOUT):
                    if self._worker is None or self._worker.returncode is not None:
                        self._worker = await asyncio.create_subprocess_exec(
                            str(PYTHON), "-X", "utf8", "-u", "-m", "travel_agent.agent.web_rag",
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                            limit=1024 * 1024,
                        )
                    worker = self._worker
                    worker.stdin.write((payload + "\n").encode("utf-8"))
                    await worker.stdin.drain()
                    result = json.loads(await worker.stdout.readline())
                if not isinstance(result, dict) or not (
                    isinstance(result.get("answer"), dict)
                    and isinstance(result.get("steps"), list)
                    and isinstance(result.get("spent_tokens"), int)
                ):
                    raise ValueError("Invalid RAG response")
                return result
            except asyncio.CancelledError:
                # Поздний ответ отменённого запроса не должен попасть в другой чат.
                await self._stop()
                raise
            except (OSError, ValueError, RuntimeError):
                await self._stop()
                raise RuntimeError("Не удалось получить ответ по документам.") from None

    async def _stop(self):
        worker, self._worker = self._worker, None
        if worker is None or worker.returncode is not None:
            return
        worker.stdin.close()
        try:
            await asyncio.wait_for(worker.wait(), timeout=3)
        except TimeoutError:
            with suppress(ProcessLookupError):
                worker.kill()
            await worker.wait()

    async def close(self):
        async with self._lock:
            await self._stop()
