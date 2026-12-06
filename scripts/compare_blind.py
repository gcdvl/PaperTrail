"""

compare_blind.py: Compare blind re-label annotations against dataset labels.

Stdlib only. Does not modify the dataset or any file other than --out.

Usage:
    python scripts/compare_blind.py --dataset PATH --sheet PATH --key PATH --out PATH
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


ID_KEYS = ["id", "item_id", "qid"]
QUESTION_KEYS = ["question", "q"]
PAPER_KEYS = ["paper", "doc", "document", "paper_id"]
ANSWERABLE_KEYS = ["answerable", "is_answerable"]
PAGE_KEYS = ["page", "pages", "evidence_page", "evidence_pages", "expected_page_numbers"]
EVIDENCE_KEYS = ["evidence", "evidence_phrase"]


def _find_key(item: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in item:
            return key
    return None


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Return (lower, upper) 95% Wilson score confidence interval for k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _clean_text_tokens(text: str) -> List[str]:
    """Remove hyphen/line-break noise and extract lowercase word tokens."""
    if not text:
        return []
    # Join words split across a hyphenated line break
    cleaned = re.sub(r"-\s*\r?\n\s*", "", text)
    # Collapse remaining whitespace/line breaks
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return re.findall(r"[a-z0-9]+", cleaned)


def parse_blind_sheet(sheet_text: str, expected_item_nums: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """
    Parse blind_sheet_labelled.md into {item_num: {"answerable": bool, "page": Optional[int], "evidence": str}}.
    Raises ValueError with a clear message if validation fails.
    """
    # Split into sections starting at "### Item N"
    item_header_re = re.compile(r"^###\s+Item\s+(\d+)\s*$", re.MULTILINE)
    matches = list(item_header_re.finditer(sheet_text))

    parsed: Dict[int, Dict[str, Any]] = {}
    for idx, match in enumerate(matches):
        item_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sheet_text)
        block = sheet_text[start:end]

        lines = block.splitlines()
        ans_raw: Optional[str] = None
        page_raw: Optional[str] = None
        evidence_lines: List[str] = []
        in_evidence = False

        for line in lines:
            if in_evidence:
                evidence_lines.append(line)
                continue

            stripped = line.strip()
            if stripped.lower().startswith("answerable (y/n):"):
                ans_raw = stripped.split(":", 1)[1].strip()
            elif stripped.lower().startswith("page (1-based):"):
                page_raw = stripped.split(":", 1)[1].strip()
            elif stripped.lower().startswith("evidence phrase"):
                in_evidence = True
                if ":" in line:
                    after_colon = line.split(":", 1)[1].strip()
                    if after_colon:
                        evidence_lines.append(after_colon)

        if not ans_raw or ans_raw.upper() not in ("Y", "N"):
            raise ValueError(
                f"Item {item_num} has missing or invalid 'Answerable (Y/N)' value: {ans_raw!r} (expected Y or N)."
            )

        is_answerable = ans_raw.upper() == "Y"
        page_num: Optional[int] = None
        if page_raw:
            try:
                page_num = int(page_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Item {item_num} has non-integer 'Page (1-based)' value: {page_raw!r}."
                ) from exc

        if is_answerable and page_num is None:
            raise ValueError(f"Item {item_num} is marked Answerable=Y but has no Page (1-based).")

        evidence_text = "\n".join(evidence_lines).strip()
        parsed[item_num] = {
            "answerable": is_answerable,
            "page": page_num,
            "evidence": evidence_text,
        }

    missing_items = [n for n in expected_item_nums if n not in parsed]
    if missing_items:
        raise ValueError(f"Missing items in labelled sheet: {missing_items}")

    return parsed


def _extract_old_answerable(item: Dict[str, Any], ans_key: Optional[str], ev_key: Optional[str]) -> Tuple[bool, str]:
    """
    Determine old answerable boolean and rule description.
    """
    if ans_key is not None:
        val = item[ans_key]
        if isinstance(val, bool):
            return val, f"key '{ans_key}'"
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "y", "1", "answerable"):
                return True, f"key '{ans_key}'"
            if low in ("false", "no", "n", "0", "unanswerable"):
                return False, f"key '{ans_key}'"
        return bool(val), f"key '{ans_key}'"

    # Fallback rule when no explicit answerable/is_answerable key exists
    has_unans_style = any(
        k in item and item[k] not in (None, "", False)
        for k in ("unanswerable", "subtype", "unanswerable_subtype")
    )
    ev_val = item.get(ev_key) if ev_key else None
    empty_ev = not ev_val or (isinstance(ev_val, str) and not ev_val.strip())
    is_ans = not (has_unans_style or empty_ev)
    return is_ans, "fallback (unanswerable/subtype field or empty evidence => unanswerable)"


def _normalize_old_pages(val: Any) -> Set[int]:
    if val is None:
        return set()
    if isinstance(val, list):
        return {int(p) for p in val}
    if isinstance(val, int):
        return {val}
    if isinstance(val, str) and val.strip():
        return {int(p.strip()) for p in val.split(",") if p.strip()}
    return set()


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Compare blind sheet labels against dataset labels."
    )
    parser.add_argument("--dataset", type=str, default="eval/new/dataset_new.json")
    parser.add_argument("--sheet", type=str, default="eval/new/blind/blind_sheet_labelled.md")
    parser.add_argument("--key", type=str, default="eval/new/blind/blind_key.json")
    parser.add_argument("--out", type=str, default="eval/new/blind/agreement_report.md")
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    sheet_path = Path(args.sheet)
    key_path = Path(args.key)
    out_path = Path(args.out)

    for label, p in [("Key", key_path), ("Dataset", dataset_path), ("Sheet", sheet_path)]:
        if not p.exists():
            print(f"ERROR: {label} file not found: {p}", file=sys.stderr)
            return 1

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    raw_dataset_bytes = dataset_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_dataset_bytes).hexdigest()
    expected_sha256 = key_data.get("dataset_sha256")
    if actual_sha256 != expected_sha256:
        print(
            f"ERROR: Dataset SHA-256 mismatch!\n"
            f"  Expected (from key): {expected_sha256}\n"
            f"  Actual (dataset):    {actual_sha256}",
            file=sys.stderr,
        )
        return 1

    loaded_dataset = json.loads(raw_dataset_bytes.decode("utf-8"))
    if isinstance(loaded_dataset, list):
        dataset_items = loaded_dataset
    elif isinstance(loaded_dataset, dict) and isinstance(loaded_dataset.get("items"), list):
        dataset_items = loaded_dataset["items"]
    else:
        print("ERROR: Dataset must be a JSON list or a dict with an 'items' list.", file=sys.stderr)
        return 1

    key_map: Dict[str, str] = key_data.get("map", {})
    if not key_map:
        print("ERROR: key['map'] is empty.", file=sys.stderr)
        return 1

    expected_item_nums = sorted(int(k) for k in key_map.keys())

    # Step 2: Parse sheet
    sheet_text = sheet_path.read_text(encoding="utf-8")
    try:
        parsed_sheet = parse_blind_sheet(sheet_text, expected_item_nums)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Step 3: Map dataset items by id
    if not dataset_items:
        print("ERROR: Dataset has no items.", file=sys.stderr)
        return 1

    id_key = _find_key(dataset_items[0], ID_KEYS)
    if id_key is None:
        print(f"ERROR: Could not find id key. First item keys: {list(dataset_items[0].keys())}")
        return 1

    items_by_id: Dict[str, Dict[str, Any]] = {str(it[id_key]): it for it in dataset_items}

    mapped_items: List[Tuple[int, str, Dict[str, Any]]] = []
    for num in expected_item_nums:
        ds_id = str(key_map[str(num)])
        if ds_id not in items_by_id:
            print(f"ERROR: Mapped id '{ds_id}' (Item {num}) not found in dataset.", file=sys.stderr)
            return 1
        mapped_items.append((num, ds_id, items_by_id[ds_id]))

    first_mapped = mapped_items[0][2]
    question_key = _find_key(first_mapped, QUESTION_KEYS)
    paper_key = _find_key(first_mapped, PAPER_KEYS)
    ans_key = _find_key(first_mapped, ANSWERABLE_KEYS)
    page_key = _find_key(first_mapped, PAGE_KEYS)
    ev_key = _find_key(first_mapped, EVIDENCE_KEYS)

    if question_key is None or paper_key is None or page_key is None or ev_key is None:
        print(
            f"ERROR: Missing required label key(s) "
            f"(question={question_key}, paper={paper_key}, page={page_key}, evidence={ev_key}). "
            f"First mapped item keys: {list(first_mapped.keys())}"
        )
        return 1

    _, ans_rule_used = _extract_old_answerable(first_mapped, ans_key, ev_key)
    print(f"Answerable detection rule: {ans_rule_used}")

    # Step 4: Compute per-item comparisons
    rows: List[Dict[str, Any]] = []
    ans_agree_count = 0
    both_y_count = 0
    page_agree_count = 0
    ids_to_remove: List[str] = []

    for num, ds_id, ds_item in mapped_items:
        my = parsed_sheet[num]
        old_ans, _ = _extract_old_answerable(ds_item, ans_key, ev_key)
        my_ans: bool = my["answerable"]
        old_pages: Set[int] = _normalize_old_pages(ds_item.get(page_key))
        my_page: Optional[int] = my["page"]
        old_ev: str = str(ds_item.get(ev_key) or "")
        my_ev: str = my["evidence"]

        answerable_agree = (old_ans == my_ans)
        if answerable_agree:
            ans_agree_count += 1

        page_agree: Optional[bool] = None
        if old_ans and my_ans:
            both_y_count += 1
            page_agree = (my_page in old_pages)
            if page_agree:
                page_agree_count += 1

        my_tokens = _clean_text_tokens(my_ev)
        old_tokens_set = set(_clean_text_tokens(old_ev))
        phrase_overlap: Optional[float] = None
        if my_tokens:
            matched = sum(1 for t in my_tokens if t in old_tokens_set)
            phrase_overlap = matched / len(my_tokens)

        disagree = (not answerable_agree) or (old_ans and my_ans and not page_agree)
        if disagree:
            ids_to_remove.append(ds_id)

        rows.append({
            "item_num": num,
            "id": ds_id,
            "paper": str(ds_item[paper_key]),
            "question": str(ds_item[question_key]),
            "old_ans": old_ans,
            "my_ans": my_ans,
            "old_pages": sorted(old_pages),
            "my_page": my_page,
            "answerable_agree": answerable_agree,
            "page_agree": page_agree,
            "phrase_overlap": phrase_overlap,
            "disagree": disagree,
        })

    n_total = len(rows)
    ans_lo, ans_hi = wilson_interval(ans_agree_count, n_total)
    page_lo, page_hi = wilson_interval(page_agree_count, both_y_count)

    # Step 5: Write Markdown report
    md: List[str] = []
    md.append("# Blind Second-Labeller Agreement Report")
    md.append("")
    md.append("## Summary")
    md.append("")
    md.append(f"- **Items evaluated:** {n_total}")
    md.append(
        f"- **Answerable agreement:** {ans_agree_count}/{n_total} "
        f"({ans_agree_count / n_total * 100:.1f}%) — "
        f"95% Wilson CI: [{ans_lo * 100:.1f}%, {ans_hi * 100:.1f}%]"
    )
    if both_y_count > 0:
        md.append(
            f"- **Page agreement (both Y):** {page_agree_count}/{both_y_count} "
            f"({page_agree_count / both_y_count * 100:.1f}%) — "
            f"95% Wilson CI: [{page_lo * 100:.1f}%, {page_hi * 100:.1f}%]"
        )
    else:
        md.append("- **Page agreement (both Y):** 0/0 (N/A)")
    md.append(f"- **Disagreements:** {len(ids_to_remove)}")
    md.append("")

    md.append("## Disagreeing Items")
    md.append("")
    disagree_rows = [r for r in rows if r["disagree"]]
    if disagree_rows:
        md.append("| Item | Dataset ID | Paper | Question | Old Label | My Label | Old Page | My Page |")
        md.append("|---:|---|---|---|---|---|---|---|")
        for r in disagree_rows:
            old_lbl = "Y" if r["old_ans"] else "N"
            my_lbl = "Y" if r["my_ans"] else "N"
            old_pg = ", ".join(str(p) for p in r["old_pages"]) if r["old_pages"] else "-"
            my_pg = str(r["my_page"]) if r["my_page"] is not None else "-"
            md.append(
                f"| {r['item_num']} | `{r['id']}` | {_md_escape(r['paper'])} | "
                f"{_md_escape(r['question'])} | {old_lbl} | "
                f"{my_lbl} | {old_pg} | {my_pg} |"
            )
    else:
        md.append("None — 100% agreement.")
    md.append("")

    md.append("## Phrase Overlap (Report Only)")
    md.append("")
    md.append("| Item | Dataset ID | Old Label | My Label | Phrase Overlap |")
    md.append("|---:|---|---|---|---|")
    for r in rows:
        old_lbl = "Y" if r["old_ans"] else "N"
        my_lbl = "Y" if r["my_ans"] else "N"
        ov_str = f"{r['phrase_overlap'] * 100:.1f}%" if r["phrase_overlap"] is not None else "N/A"
        md.append(f"| {r['item_num']} | `{r['id']}` | {old_lbl} | {my_lbl} | {ov_str} |")
    md.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md), encoding="utf-8")

    # Print summary and ids to remove to console
    print(f"Report written to: {out_path}")
    print(
        f"Answerable agreement: {ans_agree_count}/{n_total} "
        f"({ans_agree_count / n_total * 100:.1f}%), "
        f"95% Wilson CI: [{ans_lo:.4f}, {ans_hi:.4f}]"
    )
    if both_y_count > 0:
        print(
            f"Page agreement (both Y): {page_agree_count}/{both_y_count} "
            f"({page_agree_count / both_y_count * 100:.1f}%), "
            f"95% Wilson CI: [{page_lo:.4f}, {page_hi:.4f}]"
        )
    else:
        print("Page agreement (both Y): 0/0")
    print(f"Disagreements: {len(ids_to_remove)}")
    print(f"Dataset IDs to remove: {ids_to_remove}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
