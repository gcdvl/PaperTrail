"""
test_compare_blind.py: Unit tests for scripts/compare_blind.py.
"""

import hashlib
import json
from pathlib import Path
import pytest

from scripts.compare_blind import main, wilson_interval


def _setup_case(tmp_path: Path):
    dataset = [
        {
            "id": "item-agree",
            "document": "paper1.pdf",
            "question": "What is the batch size?",
            "answerable": True,
            "expected_page_numbers": [3],
            "evidence_phrase": "we use a mini-batch size of 256 samples",
        },
        {
            "id": "item-page-mismatch",
            "document": "paper1.pdf",
            "question": "What learning rate was used?",
            "answerable": True,
            "expected_page_numbers": [2, 4],
            "evidence_phrase": "learning rate of 0.001",
        },
        {
            "id": "item-ans-mismatch",
            "document": "paper2.pdf",
            "question": "How many GPUs were used?",
            "answerable": True,
            "expected_page_numbers": [7],
            "evidence_phrase": "trained on 8 NVIDIA V100 GPUs",
        },
    ]
    ds_path = tmp_path / "dataset.json"
    ds_bytes = json.dumps(dataset, indent=2).encode("utf-8")
    ds_path.write_bytes(ds_bytes)
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()

    key_data = {
        "seed": 2026,
        "n": 3,
        "dataset_sha256": ds_sha,
        "map": {
            "1": "item-agree",
            "2": "item-page-mismatch",
            "3": "item-ans-mismatch",
        },
    }
    key_path = tmp_path / "blind_key.json"
    key_path.write_text(json.dumps(key_data, indent=2), encoding="utf-8")

    # Item 1: full agreement (page 3, multi-line + hyphenated evidence)
    # Item 2: page mismatch (both Y, old=[2,4], my=5)
    # Item 3: answerable mismatch (old=Y, my=N)
    sheet_text = """### Item 1
Paper: paper1.pdf
Question: What is the batch size?

Answerable (Y/N): y
Page (1-based): 3
Evidence phrase (4-25 words, copied from the PDF): we use a mini-batch
size of 256 sam-
ples

### Item 2
Paper: paper1.pdf
Question: What learning rate was used?

Answerable (Y/N): Y
Page (1-based): 5
Evidence phrase (4-25 words, copied from the PDF): learning rate of 0.001

### Item 3
Paper: paper2.pdf
Question: How many GPUs were used?

Answerable (Y/N): n
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 
"""
    sheet_path = tmp_path / "blind_sheet_labelled.md"
    sheet_path.write_text(sheet_text, encoding="utf-8")

    return ds_path, ds_bytes, sheet_path, key_path


def test_compare_blind_counts_and_report(tmp_path: Path, capsys):
    ds_path, ds_bytes, sheet_path, key_path = _setup_case(tmp_path)
    out_path = tmp_path / "agreement_report.md"

    rc = main([
        "--dataset", str(ds_path),
        "--sheet", str(sheet_path),
        "--key", str(key_path),
        "--out", str(out_path),
    ])
    assert rc == 0
    assert out_path.exists()

    # Dataset must not be modified
    assert ds_path.read_bytes() == ds_bytes

    captured = capsys.readouterr().out
    assert "Answerable agreement: 2/3 (66.7%)" in captured
    assert "Page agreement (both Y): 1/2 (50.0%)" in captured
    assert "Disagreements: 2" in captured
    assert "item-page-mismatch" in captured
    assert "item-ans-mismatch" in captured

    report = out_path.read_text(encoding="utf-8")
    assert "2/3 (66.7%)" in report
    assert "1/2 (50.0%)" in report

    # Table of disagreeing items should list mismatches and NOT item-agree
    disagree_section = report.split("## Disagreeing Items")[1].split("## Phrase Overlap")[0]
    assert "item-page-mismatch" in disagree_section
    assert "item-ans-mismatch" in disagree_section
    assert "item-agree" not in disagree_section

    # Phrase overlap section should include all 3 items, with 100.0% for Item 1
    overlap_section = report.split("## Phrase Overlap")[1]
    assert "| 1 | `item-agree` | Y | Y | 100.0% |" in overlap_section


def test_wilson_interval_known_cases():
    # For k=2, n=3, z=1.96:
    # p=2/3, z^2/n=3.8416/3=1.280533, denom=2.280533
    # center=(0.666667 + 0.640267)/2.280533 = 0.573082
    # margin=1.96*sqrt(2/27 + 3.8416/36)/2.280533 = 0.365226
    lo, hi = wilson_interval(2, 3)
    assert lo == pytest.approx(0.207655, abs=1e-4)
    assert hi == pytest.approx(0.938509, abs=1e-4)

    # For k=1, n=2, z=1.96: symmetric around 0.5
    lo2, hi2 = wilson_interval(1, 2)
    assert lo2 == pytest.approx(0.094531, abs=1e-4)
    assert hi2 == pytest.approx(0.905469, abs=1e-4)

    # Edge case n=0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_bad_sha256_exits_1(tmp_path: Path, capsys):
    ds_path, _, sheet_path, key_path = _setup_case(tmp_path)
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    key_data["dataset_sha256"] = "0" * 64
    key_path.write_text(json.dumps(key_data), encoding="utf-8")

    out_path = tmp_path / "agreement_report.md"
    rc = main([
        "--dataset", str(ds_path),
        "--sheet", str(sheet_path),
        "--key", str(key_path),
        "--out", str(out_path),
    ])
    assert rc == 1
    assert not out_path.exists()
    err = capsys.readouterr().err
    assert "SHA-256 mismatch" in err


def test_missing_page_for_y_exits_1(tmp_path: Path, capsys):
    ds_path, _, sheet_path, key_path = _setup_case(tmp_path)
    bad_sheet = sheet_path.read_text(encoding="utf-8").replace("Page (1-based): 3", "Page (1-based): ")
    sheet_path.write_text(bad_sheet, encoding="utf-8")

    out_path = tmp_path / "agreement_report.md"
    rc = main([
        "--dataset", str(ds_path),
        "--sheet", str(sheet_path),
        "--key", str(key_path),
        "--out", str(out_path),
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Item 1" in err
