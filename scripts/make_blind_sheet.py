"""
make_blind_sheet.py: Sample a blind labelling sheet from an evaluation dataset.

Stdlib only. Does not import or run PaperTrail.

Usage:
    python scripts/make_blind_sheet.py --dataset PATH --n 22 --seed 2026 --out-dir PATH
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence


ID_KEYS = ["id", "item_id", "qid"]
QUESTION_KEYS = ["question", "q"]
PAPER_KEYS = ["paper", "doc", "document", "paper_id"]


def _find_key(item: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    """Return the first candidate key present in item, or None."""
    for key in candidates:
        if key in item:
            return key
    return None


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Generate a blind labelling sheet and key from a dataset JSON."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval/new/dataset_new.json",
        help="Path to dataset JSON (default: eval/new/dataset_new.json)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=22,
        help="Number of items to sample (default: 22)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for sampling and shuffling (default: 2026)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="eval/new/blind",
        help="Output directory for blind_sheet.md and blind_key.json (default: eval/new/blind)",
    )
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset file not found: {dataset_path}", file=sys.stderr)
        return 1

    raw_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    loaded = json.loads(raw_bytes.decode("utf-8"))

    if isinstance(loaded, list):
        items = loaded
    elif isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
        items = loaded["items"]
    else:
        print(
            "ERROR: Dataset must be a JSON list or a dict with an 'items' list.",
            file=sys.stderr,
        )
        return 1

    if not items:
        print("ERROR: Dataset contains no items.", file=sys.stderr)
        return 1

    first_item = items[0]
    if not isinstance(first_item, dict):
        print("ERROR: Dataset items must be JSON objects.", file=sys.stderr)
        return 1

    id_key = _find_key(first_item, ID_KEYS)
    question_key = _find_key(first_item, QUESTION_KEYS)
    paper_key = _find_key(first_item, PAPER_KEYS)

    if id_key is None or question_key is None or paper_key is None:
        print(f"First item keys: {list(first_item.keys())}")
        return 1

    if args.n < 0 or args.n > len(items):
        print(
            f"ERROR: Requested n={args.n} is out of range for {len(items)} items.",
            file=sys.stderr,
        )
        return 1

    rng = random.Random(args.seed)
    sampled = rng.sample(items, args.n)
    rng.shuffle(sampled)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet_lines: List[str] = []
    key_map: Dict[str, str] = {}
    paper_counts: Counter = Counter()
    answerable_count = 0
    unanswerable_count = 0

    for idx, item in enumerate(sampled, start=1):
        paper_val = str(item[paper_key])
        question_val = str(item[question_key])
        item_id = str(item[id_key])

        sheet_lines.append(f"### Item {idx}")
        sheet_lines.append(f"Paper: {paper_val}")
        sheet_lines.append(f"Question: {question_val}")
        sheet_lines.append("")
        sheet_lines.append("Answerable (Y/N): ")
        sheet_lines.append("Page (1-based): ")
        sheet_lines.append("Evidence phrase (4-25 words, copied from the PDF): ")
        sheet_lines.append("")

        key_map[str(idx)] = item_id
        paper_counts[paper_val] += 1

        if item.get("answerable") is True:
            answerable_count += 1
        elif item.get("answerable") is False:
            unanswerable_count += 1

    sheet_path = out_dir / "blind_sheet.md"
    sheet_path.write_text("\n".join(sheet_lines), encoding="utf-8")

    key_data = {
        "seed": args.seed,
        "n": args.n,
        "dataset_sha256": dataset_sha256,
        "map": key_map,
    }
    key_path = out_dir / "blind_key.json"
    key_path.write_text(json.dumps(key_data, indent=2), encoding="utf-8")

    print(f"Wrote {args.n} items to {sheet_path} and {key_path}")
    print("Per-paper counts:")
    for paper_name, count in sorted(paper_counts.items()):
        print(f"  {paper_name}: {count}")
    print(f"Draw breakdown: answerable={answerable_count}, unanswerable={unanswerable_count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
