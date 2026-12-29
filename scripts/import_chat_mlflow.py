"""Idempotent import of recorded web dialogs, preserving measured durations.

Run with the full MLflow installation, not the lightweight tracing wheel.
Historical source files contain durations but no wall-clock timestamp per turn.
The displayed timeline is explicitly reconstructed backwards from file mtime.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import time


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def import_dialogs(source: Path, tracking_uri: str, experiment_name: str):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.tracing.constant import TraceMetadataKey

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri)
    results = rows(source / "results.jsonl")
    grades = {row["id"]: row for row in rows(source / "grades.jsonl")}
    states = {row["id"]: row for row in rows(source / "states.jsonl")} if (source / "states.jsonl").exists() else {}
    config = json.loads((source / "run-config.json").read_text(encoding="utf-8"))
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    verification = json.loads((source / "verification.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256((source / "results.jsonl").read_bytes() +
                                 (source / "run-config.json").read_bytes()).hexdigest()
    runs_by_name = defaultdict(list)
    token = None
    while True:
        page = client.search_runs([experiment.experiment_id], max_results=1000, page_token=token)
        for run in page:
            runs_by_name[run.data.tags.get("mlflow.runName")].append(run)
        token = page.token
        if not token:
            break
    by_run = defaultdict(list)
    metric_values = {}
    token = None
    while True:
        page = client.search_traces(locations=[experiment.experiment_id], max_results=1000, page_token=token)
        for trace in page:
            by_run[trace.info.trace_metadata.get(TraceMetadataKey.SOURCE_RUN)].append(trace)
        token = page.token
        if not token:
            break

    def run_for(name):
        matches = runs_by_name.get(name, [])
        if len(matches) > 1:
            raise ValueError(f"Ambiguous existing runs for {name}. Inspect duplicates before import.")
        if matches:
            run = matches[0]
            previous = run.data.tags.get("travel.source_sha256")
            if previous and previous != fingerprint:
                raise ValueError(f"Source changed for {name}. Use a separate experiment.")
        else:
            run = client.create_run(experiment.experiment_id, tags={"mlflow.runName": name})
        client.set_tag(run.info.run_id, "travel.source_sha256", fingerprint)
        client.set_tag(run.info.run_id, "travel.import_version", "2")
        metric_values[run.info.run_id] = dict(run.data.metrics)
        return run.info.run_id

    def metric(run_id, key, value):
        if metric_values[run_id].get(key) != value:
            client.log_metric(run_id, key, value)
            metric_values[run_id][key] = value

    verification_run = run_for("aggregate-verification")
    for key in ("cases", "turns", "snapshot_matches", "separate_sessions", "latency_median_ms", "latency_p95_ms"):
        metric(verification_run, key, verification[key])
    metric(verification_run, "provider_200", verification["provider_responses_including_smoke"]["200"])
    for mode, value in verification["turns_by_mode"].items():
        metric(verification_run, f"turns_mode_{mode}", value)
    for key in ("stand_port", "concurrency", "benchmark_revision"):
        client.log_param(verification_run, key, config[key])
    client.log_param(verification_run, "source", "verification.json")
    for name in ("verification.json", "summary.json", "run-config.json", "grades.jsonl"):
        client.log_artifact(verification_run, str(source / name))
    client.set_terminated(verification_run)
    summary_run = run_for("aggregate-summary")
    for split, counts in summary["by_split"].items():
        for label, value in counts.items():
            metric(summary_run, f"{split.replace('/', '_')}__{label}", value)
    for label, value in summary["source_all_replies"].items():
        metric(summary_run, f"all_replies__{label}", value)
    client.log_artifact(summary_run, str(source / "summary.json"))
    client.set_terminated(summary_run)

    timeline_ns = (source / "results.jsonl").stat().st_mtime_ns - sum(
        turn["ms"] * 1_000_000 for case in results for turn in case["turns"])
    created, kept, obsolete = [], [], []
    for case in results:
        run_id = run_for(case["id"])
        grade = grades.get(case["id"], {})
        for key, value in {"split": case["split"], "mode": case["mode"],
                           "reply_class": grade.get("status", ""), "session": case["session"],
                           "rate_limited": str(case.get("rate_limited", False))}.items():
            client.set_tag(run_id, key, value)
        client.log_param(run_id, "category", case.get("category", ""))
        client.log_param(run_id, "turns_planned", len(case["messages"]))
        latencies = [turn["ms"] for turn in case["turns"]]
        for key, value in {"turns": len(latencies), "latency_ms_total": sum(latencies),
                           "latency_ms_median": statistics.median(latencies) if latencies else 0}.items():
            metric(run_id, key, value)
        existing = by_run[run_id]
        used = set()
        previous_state = None
        for number, turn in enumerate(case["turns"], 1):
            key = hashlib.sha256(f"{fingerprint}/{case['id']}/{number}/{turn['id']}".encode()).hexdigest()
            duration_ns = turn["ms"] * 1_000_000
            candidates = [t for t in existing if t.data.spans[0].get_attribute("travel.import_key") == key]
            if candidates:
                trace_id = candidates[0].info.trace_id
                kept.append(trace_id)
            else:
                state_after = states.get(turn["id"])
                errors = [step for step in turn.get("steps", []) if re.search(r"Error:|\b429\b", step)]
                span = mlflow.start_span_no_context(name=f"turn-{number}", span_type="CHAIN",
                    experiment_id=experiment.experiment_id, start_time_ns=timeline_ns,
                    inputs={"user": turn["user"], "state_before": previous_state},
                    attributes={"ms": turn["ms"], "steps": turn.get("steps", []),
                                "travel.import_key": key, "travel.import_version": 2,
                                "travel.source": "historical-import", "travel.message_id": turn["id"],
                                "travel.usage_status": "not_recorded_in_source",
                                "travel.timestamp_origin": "reconstructed_from_source_file_mtime",
                                "travel.duration_origin": "measured_web_response_ms"},
                    metadata={TraceMetadataKey.SOURCE_RUN: run_id,
                              TraceMetadataKey.TRACE_SESSION: case["session"]},
                    tags={"source": "historical-import", "timing": "measured-duration-reconstructed-timestamp"})
                span.end(outputs={"answer": turn["answer"], "state_after": state_after,
                                  "errors": errors, "usage": None, "cost": None},
                         status="ERROR" if errors else "OK", end_time_ns=timeline_ns + duration_ns)
                trace_id = span.trace_id
                created.append((trace_id, turn["ms"]))
            used.add(trace_id)
            timeline_ns += duration_ns
            previous_state = states.get(turn["id"])
        obsolete.extend(t.info.trace_id for t in existing if t.info.trace_id not in used)
        client.set_terminated(run_id, status="FAILED" if case.get("error") else "FINISHED")
    # Export new traces before deleting the obsolete import. Known IDs are the
    # readback targets; a rerun reuses them even after an interrupted import.
    mlflow.flush_trace_async_logging()
    readback_deadline = time.monotonic() + 60
    for trace_id, expected_ms in created:
        if time.monotonic() > readback_deadline:
            raise TimeoutError("Historical trace readback exceeded 60 seconds. Old traces were retained.")
        trace = client.get_trace(trace_id)
        root = trace.data.spans[0]
        assert root.end_time_ns - root.start_time_ns == expected_ms * 1_000_000, trace_id
    for start in range(0, len(obsolete), 500):
        client.delete_traces(experiment.experiment_id, trace_ids=obsolete[start:start + 500])
    report = {"experiment_id": experiment.experiment_id, "cases": len(results),
              "traces_created": len(created), "traces_reused": len(kept), "obsolete_traces_deleted": len(obsolete),
              "source_sha256": fingerprint}
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5001")
    parser.add_argument("--experiment", default="travel-agent-chat-defense-2026-12-29")
    args = parser.parse_args()
    import_dialogs(args.source, args.tracking_uri, args.experiment)
