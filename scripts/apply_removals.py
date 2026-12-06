"""
apply_removals.py: Safely remove specified item IDs from a dataset JSON after
creating a byte-for-byte backup.

Stdlib only. Does not import or run PaperTrail.

Usage:
    python scripts/apply_removals.py --dataset PATH --ids ID1 ID2 ... --backup PATH
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Union


DEFAULT_IDS = ["dlrm-01", "ddpm-05", "ddpm-06", "ddpm-08", "ddpm-10", "lora-10"]
ID_KEYS = ["id", "item_id", "qid"]
PAPER_KEYS = ["paper", "doc", "document", "paper_id"]


def _find_key(item: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in item:
            return key
    return None


def _detect_indent(raw_text: str) -> Optional[Union[int, str]]:
    """Detect JSON indentation from raw text (int spaces, str tabs, or None)."""
    if "\n" not in raw_text:
        return None
    m = re.search(r"\n([ \t]+)\S", raw_text)
    if not m:
        return 2
    ws = m.group(1)
    if "\t" in ws:
        return ws
    return len(ws)


def _is_answerable(item: Dict[str, Any]) -> bool:
    if "answerable" in item:
        return bool(item["answerable"])
    if "is_answerable" in item:
        return bool(item["is_answerable"])
    ev = item.get("evidence_phrase") or item.get("evidence")
    return bool(ev and str(ev).strip())


def _is_table_item(item: Dict[str, Any]) -> bool:
    return item.get("table") is True or item.get("qtype") == "table"


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Remove specified item IDs from a dataset JSON with byte-for-byte backup."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval/new/dataset_new.json",
        help="Path to dataset JSON (default: eval/new/dataset_new.json)",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=DEFAULT_IDS,
        help="Item IDs to remove",
    )
    parser.add_argument(
        "--backup",
        type=str,
        default="eval/new/dataset_new_pre_removal.json",
        help="Backup path for original dataset bytes (default: eval/new/dataset_new_pre_removal.json)",
    )
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    backup_path = Path(args.backup)

    if not dataset_path.exists():
        print(f"ERROR: Dataset file not found: {dataset_path}", file=sys.stderr)
        return 1

    raw_bytes = dataset_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    loaded = json.loads(raw_text)

    if isinstance(loaded, list):
        items = loaded
        is_wrapped = False
    elif isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
        items = loaded["items"]
        is_wrapped = True
    else:
        print("ERROR: Dataset must be a JSON list or a dict with an 'items' list.", file=sys.stderr)
        return 1

    if not items:
        print("ERROR: Dataset contains no items.", file=sys.stderr)
        return 1

    id_key = _find_key(items[0], ID_KEYS)
    if id_key is None:
        print(f"ERROR: Could not find id key in first item: {list(items[0].keys())}", file=sys.stderr)
        return 1

    paper_key = _find_key(items[0], PAPER_KEYS)

    # Check every id in --ids exists exactly once
    id_counts = Counter(str(it.get(id_key)) for it in items)
    target_ids: List[str] = list(args.ids)
    if len(set(target_ids)) != len(target_ids):
        print("ERROR: Duplicate IDs provided in --ids.", file=sys.stderr)
        return 1

    bad_ids = [tid for tid in target_ids if id_counts[tid] != 1]
    if bad_ids:
        details = ", ".join(f"{tid} (count={id_counts[tid]})" for tid in bad_ids)
        print(f"ERROR: Every ID in --ids must exist exactly once in dataset: {details}", file=sys.stderr)
        return 1

    # Check backup does not already exist
    if backup_path.exists():
        print(f"ERROR: Backup file already exists (will not overwrite): {backup_path}", file=sys.stderr)
        return 1

    # Copy original bytes byte-for-byte to backup
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_bytes(raw_bytes)
    backup_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Remove target items while preserving order and structure
    remove_set = set(target_ids)
    filtered_items = [it for it in items if str(it.get(id_key)) not in remove_set]

    if is_wrapped:
        new_data: Any = dict(loaded)
        new_data["items"] = filtered_items
    else:
        new_data = filtered_items

    indent = _detect_indent(raw_text)
    new_text = json.dumps(new_data, indent=indent, ensure_ascii=False)
    if raw_text.endswith("\n") and not new_text.endswith("\n"):
        new_text += "\n"

    new_bytes = new_text.encode("utf-8")
    dataset_path.write_bytes(new_bytes)
    new_sha256 = hashlib.sha256(new_bytes).hexdigest()

    # Compute summary stats on the updated dataset
    n_before = len(items)
    n_after = len(filtered_items)
    ans_count = sum(1 for it in filtered_items if _is_answerable(it))
    unans_count = n_after - ans_count

    per_paper: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [ans, unans]
    for it in filtered_items:
        paper_name = str(it.get(paper_key, "<unknown>")) if paper_key else "<unknown>"
        if _is_answerable(it):
            per_paper[paper_name][0] += 1
        else:
            per_paper[paper_name][1] += 1

    table_count = sum(1 for it in filtered_items if _is_answerable(it) and _is_table_item(it))
    table_share = (table_count / ans_count * 100.0) if ans_count > 0 else 0.0

    print(f"Items before: {n_before}")
    print(f"Items after:  {n_after} (removed {n_before - n_after})")
    print(f"Answerable:   {ans_count}")
    print(f"Unanswerable: {unans_count}")
    print("Counts per paper:")
    for paper_name, (p_ans, p_unans) in sorted(per_paper.items()):
        print(f"  {paper_name}: answerable={p_ans}, unanswerable={p_unans}, total={p_ans + p_unans}")
    print(f"Table items (among answerable): {table_count}/{ans_count} ({table_share:.1f}%)")
    print(f"Backup SHA-256 ({backup_path}): {backup_sha256}")
    print(f"New SHA-256    ({dataset_path}): {new_sha256}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
