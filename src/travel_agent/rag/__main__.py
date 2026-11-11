"""Run with `uv run travel-rag ...` or `python -m travel_agent.rag ...`."""

import argparse
import json
import sys
from pathlib import Path

from .evaluation import evaluate
from .service import TravelRAG, default_documents_dir, format_context


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RAG по правилам travel-agent")
    parser.add_argument("--documents", type=Path, default=default_documents_dir())
    parser.add_argument("--mode", choices=["lexical", "hybrid"], default="lexical")
    parser.add_argument("--cache", type=Path, default=Path(".cache/rag/e5-vectors.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="Проверить документы и построить индекс")
    for command in ("search", "ask"):
        cmd = sub.add_parser(command)
        cmd.add_argument("query")
        cmd.add_argument("-k", type=int, default=5)
        cmd.add_argument("--json", action="store_true")
    evaluation = sub.add_parser("eval", help="Оценить поиск на отдельной разметке разделов")
    evaluation.add_argument("--dataset", type=Path)
    evaluation.add_argument("-k", type=int, default=3)
    evaluation.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rag = TravelRAG(args.documents, mode=args.mode, cache_path=args.cache)
        if args.command == "index":
            print(json.dumps({"documents": len({c.source for c in rag.chunks}),
                              "chunks": len(rag.chunks), "mode": args.mode}, ensure_ascii=False))
        elif args.command == "search":
            hits = rag.search(args.query, args.k)
            if args.json:
                print(json.dumps([hit.to_dict() for hit in hits], ensure_ascii=False, indent=2))
            else:
                print(format_context(hits)[0] or "Нет подходящих фрагментов.")
        elif args.command == "ask":
            answer = rag.answer(args.query, k=args.k)
            print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2) if args.json else answer.text)
        else:
            dataset = args.dataset if args.dataset is not None else args.documents.parent / "rag_eval" / "retrieval.jsonl"
            report = evaluate(rag, dataset, args.k)
            print(json.dumps(report if args.json else {k: v for k, v in report.items() if k != "details"},
                             ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"RAG: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
