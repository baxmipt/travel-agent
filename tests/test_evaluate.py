from travel_agent.agent.evaluate import summarize


def test_summarize_counts_cases_with_errors_and_unverified_recommendations():
    rows = [
        {
            "expected_entities": {"flight_id": "FL-101"},
            "entity_matches": {"flight_id": True},
            "answer": {"outcome_type": "recommendation"},
            "outcome_match": True,
            "latency_ms": 100,
            "tokens": {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0},
            "audit": {"within_budget": True, "price_matches": True, "violations": []},
        },
        {
            "expected_entities": {"flight_id": "FL-102"},
            "error": "TimeoutError",
        },
        {
            "expected_entities": {},
            "answer": {"outcome_type": "recommendation"},
            "outcome_match": True,
            "latency_ms": 200,
            "tokens": {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0},
            "audit": {
                "within_budget": None, "price_matches": False, "violations": ["unavailable_offer"],
            },
        },
        {
            "expected_entities": {"hotel_id": "HT-101"},
            "entity_matches": {"hotel_id": True},
            "answer": {"outcome_type": "recommendation"},
            "outcome_match": True,
            "error": "AuditError",
        },
    ]

    metrics = summarize(rows)

    assert metrics["outcome"] == {"passed": 2, "checked": 4}
    assert metrics["entities_exact"] == {"passed": 1, "checked": 3}
    assert metrics["entities"]["flight_id"] == {"passed": 1, "checked": 2}
    assert metrics["entities"]["hotel_id"] == {"passed": 0, "checked": 1}
    for metric in ("within_budget", "price_matches", "constraints"):
        assert metrics[metric] == {"passed": 1, "checked": 3}
