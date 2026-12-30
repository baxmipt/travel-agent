import asyncio
import json

from mcp import Client

from travel_agent.agent.graph import SESSION_TOKEN_LIMIT, _tokens
from travel_agent.agent.mcp_clients import knowledge_base_parameters, qdrant_find
from travel_agent.agent.observability import invoke_llm, observe
from travel_agent.agent.semantic import SELECT, answer_part, answer_with_support
from travel_agent.agent.compound import parts
from travel_agent.rag.clauses import ClauseIndex
from travel_agent.rag.search import PolicySearch
from travel_agent.agent.web_policy import _web_overview


class WebRules:
    def __init__(self):
        self.search = PolicySearch("hybrid")
        self.clauses = ClauseIndex(self.search.entries)
        self._lock = asyncio.Lock()
        self._owner = None

    async def _own_client(self, ready, stop):
        try:
            async with Client(knowledge_base_parameters(self.search.remote_limit)) as client:
                ready.set_result(client)
                await stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise

    async def _client(self):
        if self._owner is None or self._owner.done():
            self._ready = asyncio.get_running_loop().create_future()
            self._stop = asyncio.Event()
            self._owner = asyncio.create_task(self._own_client(self._ready, self._stop))
        return await asyncio.shield(self._ready)

    async def close(self):
        async with self._lock:
            if self._owner is not None:
                self._stop.set()
                await self._owner
                self._owner = None

    async def answer(self, question, model, spent_tokens=0):
        async with self._lock:
            overview = _web_overview(question, self.search.entries)
            if overview:
                with observe("rules.overview", "RETRIEVER", {"query": question},
                             {"retrieval.strategy": "complete_source_section"}) as span:
                    if span:
                        span.set_outputs({"answer": overview.to_dict(), "status": "verified"})
                return overview, "verified", spent_tokens
            client = await self._client()

            async def search(query):
                with observe("rules.retrieve", "RETRIEVER", {"query": query},
                             {"retrieval.strategy": "hybrid", "retrieval.top_k": 3}) as span:
                    entries = await self.search.search(query, lambda q: qdrant_find(client, q))
                    if span:
                        span.set_outputs({"entries": entries})
                    return entries

            async def rank(query):
                with observe("rules.clauses", "RETRIEVER", {"query": query}) as span:
                    entries = await asyncio.to_thread(self.clauses.rank, query)
                    if span:
                        span.set_attribute("retrieval.strategy", "bm25" if self.clauses._unavailable else "bm25_e5")
                        span.set_outputs({"entries": entries})
                    return entries

            async def generate(query, context, system):
                nonlocal spent_tokens
                if spent_tokens >= SESSION_TOKEN_LIMIT:
                    return "NO_ANSWER"
                result = await invoke_llm(model, [
                    ("system", system),
                    ("human", json.dumps({"вопрос": query, "выдержки": context}, ensure_ascii=False)),
                ], purpose="rules.select" if system == SELECT else "rules.verify")
                usage = _tokens(result)
                spent_tokens += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
                return result.content if isinstance(result.content, str) else ""

            with observe("rules.exp2", "CHAIN", {"query": question},
                         {"rag.answer_mode": "exp2"}) as span:
                answer, status = await answer_with_support(question, search, generate, rank)
                if status == "no_answer" and len(parts(question)) == 1:
                    entries = await rank(question)
                    sources = {e['chunk_id']: e for e in self.search.entries}
                    async def no_extra(query):
                        return []
                    for entry in entries[:3]:
                        source = sources[entry['chunk_id']]
                        with observe("rules.recover", "CHAIN", {"query": question, "entry": source},
                                     {"rag.recovery": "isolated_source"}) as recovery:
                            candidate, checked = await answer_part(question, [source], no_extra, generate, focused=True)
                            if recovery:
                                recovery.set_outputs({"status": checked, "answer": candidate.to_dict()})
                        if checked == "verified":
                            answer, status = candidate, checked
                            break
                if span:
                    span.set_outputs({"answer": answer.to_dict(), "status": status,
                                      "spent_tokens": spent_tokens})
                return answer, status, spent_tokens
