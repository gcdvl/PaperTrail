"""
test_run_baseline.py: Offline unit tests for scripts/run_baseline.py.
No Gemini API calls are made.
"""

import json
import pytest

from scripts.run_baseline import (
    compute_set_metrics,
    evaluate_single_item,
    wilson_interval,
)
from src.chunker import Chunk
from src.llm_client import StubLLMClient


def test_wilson_interval_known_values():
    # k=2, n=3 -> ~[0.2077, 0.9385]
    lo, hi = wilson_interval(2, 3)
    assert lo == pytest.approx(0.207655, abs=1e-4)
    assert hi == pytest.approx(0.938509, abs=1e-4)

    # k=1, n=2 -> symmetric around 0.5
    lo_sym, hi_sym = wilson_interval(1, 2)
    assert lo_sym == pytest.approx(0.094531, abs=1e-4)
    assert hi_sym == pytest.approx(0.905469, abs=1e-4)

    # k=0, n=10 -> lower bound 0.0, upper bound > 0
    lo_zero, hi_zero = wilson_interval(0, 10)
    assert lo_zero == 0.0
    assert hi_zero == pytest.approx(0.2775, abs=1e-3)

    # n=0 edge case
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_refusal_and_false_refusal_counting():
    fake_records = [
        # 1. Answerable, non-table, answered with valid citation, R@1 hit
        {
            "id": "a1",
            "expected_answerable": True,
            "table": False,
            "r_at_1": 1.0,
            "r_at_3": 1.0,
            "r_at_5": 1.0,
            "model_answerable": True,
            "citations": ["doc::p1::c1"],
            "citations_valid": True,
            "parse_ok": True,
            "infra_error": None,
        },
        # 2. Answerable, non-table, FALSE REFUSAL (model_answerable=False)
        {
            "id": "a2",
            "expected_answerable": True,
            "table": False,
            "r_at_1": 0.0,
            "r_at_3": 1.0,
            "r_at_5": 1.0,
            "model_answerable": False,
            "citations": [],
            "citations_valid": True,
            "parse_ok": True,
            "infra_error": None,
        },
        # 3. Answerable, table, answered with invalid citation, R@5 hit
        {
            "id": "t1",
            "expected_answerable": True,
            "table": True,
            "r_at_1": 0.0,
            "r_at_3": 0.0,
            "r_at_5": 1.0,
            "model_answerable": True,
            "citations": ["doc::p99::c99"],
            "citations_valid": False,
            "parse_ok": True,
            "infra_error": None,
        },
        # 4. Unanswerable, non-table, CORRECT REFUSAL
        {
            "id": "u1",
            "expected_answerable": False,
            "table": False,
            "r_at_1": 0.0,
            "r_at_3": 0.0,
            "r_at_5": 0.0,
            "model_answerable": False,
            "citations": [],
            "citations_valid": True,
            "parse_ok": True,
            "infra_error": None,
        },
        # 5. Unanswerable, non-table, WRONGLY ANSWERED (not refused)
        {
            "id": "u2",
            "expected_answerable": False,
            "table": False,
            "r_at_1": 0.0,
            "r_at_3": 0.0,
            "r_at_5": 0.0,
            "model_answerable": True,
            "citations": ["doc::p1::c1"],
            "citations_valid": True,
            "parse_ok": True,
            "infra_error": None,
        },
    ]

    metrics = compute_set_metrics(fake_records)
    ov = metrics["overall"]

    # Answerable: 3 items (a1, a2, t1)
    assert ov["r_at_1"]["k"] == 1 and ov["r_at_1"]["n"] == 3
    assert ov["r_at_3"]["k"] == 2 and ov["r_at_3"]["n"] == 3
    assert ov["r_at_5"]["k"] == 3 and ov["r_at_5"]["n"] == 3

    # Correct refusal on unanswerable: 1/2 (u1 refused, u2 answered)
    assert ov["correct_refusal"]["k"] == 1
    assert ov["correct_refusal"]["n"] == 2
    assert ov["correct_refusal"]["rate"] == pytest.approx(0.5)

    # False refusal on answerable: 1/3 (a2 refused)
    assert ov["false_refusal"]["k"] == 1
    assert ov["false_refusal"]["n"] == 3

    # Citation validity: 3 answered with citations (a1 valid, t1 invalid, u2 valid) => 2/3
    assert ov["citation_validity"]["k"] == 2
    assert ov["citation_validity"]["n"] == 3

    # Table subgroup: 1 item (t1)
    tb = metrics["table"]
    assert tb["r_at_1"]["k"] == 0 and tb["r_at_1"]["n"] == 1
    assert tb["r_at_5"]["k"] == 1 and tb["r_at_5"]["n"] == 1
    assert tb["false_refusal"]["k"] == 0 and tb["false_refusal"]["n"] == 1

    # Non-table subgroup: 4 items (a1, a2, u1, u2)
    nt = metrics["non_table"]
    assert nt["false_refusal"]["k"] == 1 and nt["false_refusal"]["n"] == 2
    assert nt["correct_refusal"]["k"] == 1 and nt["correct_refusal"]["n"] == 2


def test_evaluate_single_item_with_stub_llm():
    chunks = [
        Chunk(
            passage_id="paper.pdf::p2::c1",
            document_name="paper.pdf",
            page_number=2,
            text="The model uses a batch size of 64 during pretraining.",
            char_count=53,
        )
    ]
    item = {
        "id": "x-01",
        "document": "paper.pdf",
        "question": "What batch size is used during pretraining?",
        "answerable": True,
        "expected_page_numbers": [2],
        "evidence_phrase": "batch size of 64 during pretraining",
        "table": False,
    }
    stub = StubLLMClient(
        json.dumps({
            "answerable": True,
            "answer": "The batch size is 64.",
            "citations": ["paper.pdf::p2::c1"],
        })
    )
    rec = evaluate_single_item(item, chunks, stub, top_k=5)
    assert rec["r_at_1"] == 1.0
    assert rec["model_answerable"] is True
    assert rec["refusal"] is False
    assert rec["citations_valid"] is True
    assert rec["citations"] == ["paper.pdf::p2::c1"]
