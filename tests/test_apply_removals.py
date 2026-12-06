"""
test_apply_removals.py: Unit tests for scripts/apply_removals.py.
"""

import hashlib
import json
from pathlib import Path

from scripts.apply_removals import main


def _make_dataset() -> list[dict]:
    return [
        {
            "id": "p1-01",
            "document": "paper1.pdf",
            "question": "Q1?",
            "answerable": True,
            "qtype": "definition",
            "table": False,
        },
        {
            "id": "p1-02",
            "document": "paper1.pdf",
            "question": "Q2?",
            "answerable": True,
            "qtype": "table",
            "table": True,
        },
        {
            "id": "p1-u01",
            "document": "paper1.pdf",
            "question": "UQ1?",
            "answerable": False,
            "subtype": "a",
        },
        {
            "id": "p2-01",
            "document": "paper2.pdf",
            "question": "Q3?",
            "answerable": True,
            "qtype": "number",
            "table": False,
        },
        {
            "id": "p2-u01",
            "document": "paper2.pdf",
            "question": "UQ2?",
            "answerable": False,
            "subtype": "b",
        },
    ]


def test_correct_removal_and_backup(tmp_path: Path, capsys):
    ds_path = tmp_path / "dataset.json"
    backup_path = tmp_path / "backup.json"
    orig_text = json.dumps(_make_dataset(), indent=4) + "\n"
    orig_bytes = orig_text.encode("utf-8")
    ds_path.write_bytes(orig_bytes)
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    rc = main([
        "--dataset", str(ds_path),
        "--ids", "p1-02", "p2-u01",
        "--backup", str(backup_path),
    ])
    assert rc == 0

    # Backup matches original byte-for-byte
    assert backup_path.exists()
    assert backup_path.read_bytes() == orig_bytes

    # Updated dataset has items removed, preserves indent=4 and key order
    new_text = ds_path.read_text(encoding="utf-8")
    assert new_text.startswith("[\n    {")
    assert new_text.endswith("\n")
    new_items = json.loads(new_text)
    assert [it["id"] for it in new_items] == ["p1-01", "p1-u01", "p2-01"]
    assert list(new_items[0].keys()) == ["id", "document", "question", "answerable", "qtype", "table"]

    new_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    captured = capsys.readouterr().out
    assert "Items before: 5" in captured
    assert "Items after:  3" in captured
    assert "Answerable:   2" in captured
    assert "Unanswerable: 1" in captured
    assert "paper1.pdf: answerable=1, unanswerable=1, total=2" in captured
    assert "paper2.pdf: answerable=1, unanswerable=0, total=1" in captured
    assert "0/2 (0.0%)" in captured
    assert orig_sha in captured
    assert new_sha in captured


def test_missing_id_exits_1_with_no_change(tmp_path: Path, capsys):
    ds_path = tmp_path / "dataset.json"
    backup_path = tmp_path / "backup.json"
    orig_bytes = json.dumps(_make_dataset(), indent=2).encode("utf-8")
    ds_path.write_bytes(orig_bytes)

    rc = main([
        "--dataset", str(ds_path),
        "--ids", "p1-01", "does-not-exist",
        "--backup", str(backup_path),
    ])
    assert rc == 1
    assert ds_path.read_bytes() == orig_bytes
    assert not backup_path.exists()
    err = capsys.readouterr().err
    assert "does-not-exist" in err


def test_existing_backup_exits_1(tmp_path: Path, capsys):
    ds_path = tmp_path / "dataset.json"
    backup_path = tmp_path / "backup.json"
    orig_bytes = json.dumps(_make_dataset(), indent=2).encode("utf-8")
    ds_path.write_bytes(orig_bytes)

    existing_backup_bytes = b"do not overwrite me"
    backup_path.write_bytes(existing_backup_bytes)

    rc = main([
        "--dataset", str(ds_path),
        "--ids", "p1-01",
        "--backup", str(backup_path),
    ])
    assert rc == 1
    assert ds_path.read_bytes() == orig_bytes
    assert backup_path.read_bytes() == existing_backup_bytes
    err = capsys.readouterr().err
    assert "already exists" in err
