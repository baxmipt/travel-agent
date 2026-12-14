import argparse
import asyncio
import json
from uuid import uuid4

from travel_agent.agent.runtime import MissingCredentials, open_agent, run_turn


async def run(group_id: str | None, query: str | None, mode: str = "graph") -> None:
    thread_id = uuid4().hex
    async with open_agent(mode) as (graph, _):
        if query is not None:
            result = await run_turn(graph, query, group_id, thread_id)
            print(json.dumps(result["answer"], ensure_ascii=False, indent=2))
            return
        while True:
            try:
                query = input("Запрос (пустая строка завершает сеанс): ").strip()
            except EOFError:
                return
            if not query:
                return
            result = await run_turn(graph, query, group_id, thread_id)
            print(json.dumps(result["answer"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент-планировщик путешествий")
    parser.add_argument("--group", help="ID группы, например G-0002")
    parser.add_argument("--mode", choices=["graph", "agent"], default="graph",
                        help="graph — детерминированный маршрут, agent — модель сама выбирает шаги")
    parser.add_argument("query", nargs="?", help="Один запрос. Без параметра откроется диалог.")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.group, args.query, args.mode))
    except MissingCredentials as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
