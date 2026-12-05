"""
test_make_blind_sheet.py: Unit tests for scripts/make_blind_sheet.py.
"""

import hashlib
import json
from pathlib import Path

from scripts.make_blind_sheet import main


def _make_fake_dataset() -> list[dict]:
    return [
        {
            "id": "SECRET_ID_ALPHA_01",
            "document": "paper_a.pdf",
            "question": "What is the learning rate schedule?",
            "answerable": True,
            "expected_page_numbers": [99],
            "evidence_phrase": "UNIQUE_EVIDENCE_PHRASE_ONE",
            "notes": "SECRET_NOTE_ONE",
            "qtype": "number",
        },
        {
            "id": "SECRET_ID_BETA_02",
            "document": "paper_b.pdf",
            "question": "How many layers are in the encoder?",
            "answerable": True,
            "expected_page_numbers": [88],
            "evidence_phrase": "UNIQUE_EVIDENCE_PHRASE_TWO",
            "notes": "SECRET_NOTE_TWO",
            "qtype": "definition",
        },
        {
            "id": "SECRET_ID_GAMMA_U01",
            "document": "paper_a.pdf",
            "question": "What color was the server rack?",
            "answerable": False,
            "expected_page_numbers": [],
            "evidence_phrase": None,
            "subtype": "c",
            "search_terms": ["color", "server", "rack"],
            "notes": "SECRET_NOTE_THREE",
        },
        {
            "id": "SECRET_ID_DELTA_03",
            "document": "paper_c.pdf",
            "question": "Which optimizer is used for pretraining?",
            "answerable": True,
            "expected_page_numbers": [77],
            "evidence_phrase": "UNIQUE_EVIDENCE_PHRASE_FOUR",
            "notes": "SECRET_NOTE_FOUR",
            "qtype": "method",
        },
    ]


def test_same_seed_gives_identical_output(tmp_path: Path):
    ds_path = tmp_path / "dataset.json"
    ds_bytes = json.dumps(_make_fake_dataset(), indent=2).encode("utf-8")
    ds_path.write_bytes(ds_bytes)
    expected_sha = hashlib.sha256(ds_bytes).hexdigest()

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    rc1 = main(["--dataset", str(ds_path), "--n", "3", "--seed", "2026", "--out-dir", str(out1)])
    rc2 = main(["--dataset", str(ds_path), "--n", "3", "--seed", "2026", "--out-dir", str(out2)])

    assert rc1 == 0
    assert rc2 == 0

    sheet1 = (out1 / "blind_sheet.md").read_text(encoding="utf-8")
    sheet2 = (out2 / "blind_sheet.md").read_text(encoding="utf-8")
    assert sheet1 == sheet2

    key1 = json.loads((out1 / "blind_key.json").read_text(encoding="utf-8"))
    key2 = json.loads((out2 / "blind_key.json").read_text(encoding="utf-8"))
    assert key1 == key2
    assert key1["seed"] == 2026
    assert key1["n"] == 3
    assert key1["dataset_sha256"] == expected_sha
    assert list(key1["map"].keys()) == ["1", "2", "3"]


def test_sheet_contains_no_label_values(tmp_path: Path, capsys):
    items = _make_fake_dataset()
    ds_path = tmp_path / "dataset.json"
    ds_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    out_dir = tmp_path / "blind"
    rc = main(["--dataset", str(ds_path), "--n", "4", "--seed", "42", "--out-dir", str(out_dir)])
    assert rc == 0

    sheet = (out_dir / "blind_sheet.md").read_text(encoding="utf-8")

    # Verify expected visible structure
    assert "### Item 1" in sheet
    assert "### Item 4" in sheet
    assert "Answerable (Y/N): " in sheet
    assert "Page (1-based): " in sheet
    assert "Evidence phrase (4-25 words, copied from the PDF): " in sheet

    # Verify none of the label fields' values or IDs appear in the sheet
    forbidden_values = [
        "SECRET_ID_ALPHA_01",
        "SECRET_ID_BETA_02",
        "SECRET_ID_GAMMA_U01",
        "SECRET_ID_DELTA_03",
        "UNIQUE_EVIDENCE_PHRASE_ONE",
        "UNIQUE_EVIDENCE_PHRASE_TWO",
        "UNIQUE_EVIDENCE_PHRASE_FOUR",
        "SECRET_NOTE_ONE",
        "SECRET_NOTE_TWO",
        "SECRET_NOTE_THREE",
        "SECRET_NOTE_FOUR",
        "99",
        "88",
        "77",
        "True",
        "False",
    ]
    for val in forbidden_values:
        assert val not in sheet

    # Verify console output has summary counts
    captured = capsys.readouterr().out
    assert "4 items" in captured
    assert "answerable=3, unanswerable=1" in captured


def test_dict_items_format_and_alt_keys(tmp_path: Path):
    ds_path = tmp_path / "wrapped.json"
    wrapped = {
        "version": 1,
        "items": [
            {
                "qid": "Q_ALT_1",
                "doc": "alt_paper.pdf",
                "q": "Alternative question text?",
                "answerable": False,
            }
        ],
    }
    ds_path.write_text(json.dumps(wrapped), encoding="utf-8")

    out_dir = tmp_path / "out_alt"
    rc = main(["--dataset", str(ds_path), "--n", "1", "--seed", "7", "--out-dir", str(out_dir)])
    assert rc == 0

    sheet = (out_dir / "blind_sheet.md").read_text(encoding="utf-8")
    assert "Paper: alt_paper.pdf" in sheet
    assert "Question: Alternative question text?" in sheet
    assert "Q_ALT_1" not in sheet

    key_data = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
    assert key_data["map"] == {"1": "Q_ALT_1"}


def test_missing_required_key_exits_1(tmp_path: Path, capsys):
    ds_path = tmp_path / "bad.json"
    ds_path.write_text(json.dumps([{"id": "x1", "title": "missing question and paper"}]), encoding="utf-8")

    out_dir = tmp_path / "out_bad"
    rc = main(["--dataset", str(ds_path), "--n", "1", "--out-dir", str(out_dir)])
    assert rc == 1
    captured = capsys.readouterr().out
    assert "title" in captured
