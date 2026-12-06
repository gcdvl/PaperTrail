"""
run_baseline.py: Run the pre-registered PaperTrail baseline evaluation on the
frozen old set (eval/dataset_all.json) and frozen new set (eval/new/dataset_new.json).

Follows eval/PREREGISTRATION_BASELINE.md:
- Retrieval: BM25, top-5
- Prompt: current prompt in src/answerer.py
- Answerer: GeminiLLMClient (model from GEMINI_MODEL)
- Reuses src.metrics (passage_recall_at_k, summarize_answer_metrics) and
  scripts.run_answer_eval citation validity logic.

Usage:
    python scripts/run_baseline.py --commit <git_hash> [--out-dir eval/baseline_v1]
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.answerer import AnswerResult, _strip_code_fences, answer_question
from src.chunker import Chunk, chunk_document
from src.extractor import extract_text_from_pdf
from src.llm_client import GeminiLLMClient, LLMClient
from src.metrics import passage_recall_at_k, summarize_answer_metrics
from src.retriever import retrieve

EXPECTED_NEW_DATASET_SHA256 = (
    "b03a2c96750ade17282a21a680e787bf3af4bf9bf537f6b453ec492998b3342c"
)
OLD_DATASET_PATH = PROJECT_ROOT / "eval" / "dataset_all.json"
NEW_DATASET_PATH = PROJECT_ROOT / "eval" / "new" / "dataset_new.json"
OLD_PAPERS_DIR = PROJECT_ROOT / "papers"
NEW_PAPERS_DIR = PROJECT_ROOT / "eval" / "new" / "papers_new"

# 15 RPM => >= 4.0s per call; 4.5s gives safe margin for free-tier rate limits.
DEFAULT_CALL_DELAY = 4.5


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


def _rate_entry(k: int, n: int) -> Dict[str, Any]:
    lo, hi = wilson_interval(k, n)
    rate = (k / n) if n > 0 else 0.0
    return {
        "k": k,
        "n": n,
        "rate": round(rate, 4),
        "wilson_95_low": round(lo, 4),
        "wilson_95_high": round(hi, 4),
    }


def _format_rate_entry(entry: Dict[str, Any]) -> str:
    k, n = entry["k"], entry["n"]
    if n == 0:
        return "0/0 (N/A)"
    pct = entry["rate"] * 100.0
    lo = entry["wilson_95_low"] * 100.0
    hi = entry["wilson_95_high"] * 100.0
    return f"{k}/{n} ({pct:.1f}% [{lo:.1f}%, {hi:.1f}%])"


def _is_table_item(item: Dict[str, Any]) -> bool:
    return bool(item.get("table") is True or item.get("qtype") == "table")


def _compute_citations_valid(
    answer_res: AnswerResult, retrieved_ids: set
) -> Tuple[bool, List[str]]:
    """Same citation validity rule as scripts/run_answer_eval.py."""
    raw_citations: List[str] = []
    raw_answerable = answer_res.answerable
    if answer_res.parse_ok and answer_res.raw_response:
        try:
            cleaned_raw = _strip_code_fences(answer_res.raw_response)
            raw_data = json.loads(cleaned_raw)
            raw_citations = list(raw_data.get("citations") or [])
            raw_answerable = bool(raw_data.get("answerable", False))
        except Exception:
            raw_citations = list(answer_res.citations)
    else:
        raw_citations = list(answer_res.citations)

    if raw_citations:
        citations_valid = all(cid in retrieved_ids for cid in raw_citations)
    elif raw_answerable:
        citations_valid = False
    else:
        citations_valid = True
    return citations_valid, raw_citations


def evaluate_single_item(
    item: Dict[str, Any],
    chunks: Sequence[Chunk],
    llm: LLMClient,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run BM25 top-k + answer_question on one item and return raw record."""
    item_id = item["id"]
    doc_name = item["document"]
    question = item["question"]
    expected_answerable = item["answerable"]
    evidence_phrase = item.get("evidence_phrase")
    is_table = _is_table_item(item)

    passages = retrieve(chunks, question, top_k=top_k)
    retrieved_passages = [p.passage for p in passages]
    retrieved_ids = {p.passage_id for p in passages}
    passage_dicts = [{"id": p.passage_id, "text": p.passage} for p in passages]

    if expected_answerable is True and evidence_phrase:
        r1 = passage_recall_at_k(retrieved_passages, evidence_phrase, k=1)
        r3 = passage_recall_at_k(retrieved_passages, evidence_phrase, k=3)
        r5 = passage_recall_at_k(retrieved_passages, evidence_phrase, k=5)
    else:
        r1 = r3 = r5 = 0.0

    answer_res: AnswerResult = answer_question(question, passage_dicts, llm)
    citations_valid, raw_citations = _compute_citations_valid(answer_res, retrieved_ids)

    return {
        "id": item_id,
        "document": doc_name,
        "question": question,
        "expected_answerable": expected_answerable,
        "table": is_table,
        "qtype": item.get("qtype"),
        "subtype": item.get("subtype"),
        "evidence_phrase": evidence_phrase,
        "expected_page_numbers": item.get("expected_page_numbers", []),
        "retrieved": [
            {
                "passage_id": p.passage_id,
                "page_number": p.page_number,
                "score": round(p.score, 4),
                "rank": p.rank,
                "text": p.passage,
            }
            for p in passages
        ],
        "r_at_1": r1,
        "r_at_3": r3,
        "r_at_5": r5,
        "model_answerable": answer_res.answerable,
        "refusal": not answer_res.answerable,
        "answer": answer_res.answer,
        "citations": answer_res.citations,
        "raw_citations": raw_citations,
        "citations_valid": citations_valid,
        "parse_ok": answer_res.parse_ok,
        "raw_response": answer_res.raw_response,
        "infra_error": None,
    }


def _is_infra_exception(exc: Exception) -> bool:
    """Return True for rate limit, network, or timeout infrastructure errors."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    msg = str(exc).lower()
    if any(tok in msg for tok in ("rate limit", "429", "503", "timeout", "timed out", "connection", "network")):
        return True
    if isinstance(exc, RuntimeError) and "retry attempts" in msg:
        return True
    return False


def compute_subgroup_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute R@1, R@3, R@5 (answerable), correct refusal (unanswerable),
    false refusal (answerable), and citation validity using src.metrics.summarize_answer_metrics,
    with 95% Wilson intervals on every rate.
    """
    valid_records = [r for r in records if not r.get("infra_error")]
    ans_records = [r for r in valid_records if r.get("expected_answerable") is True]
    n_ans = len(ans_records)

    r1_k = sum(1 for r in ans_records if r.get("r_at_1", 0.0) >= 1.0)
    r3_k = sum(1 for r in ans_records if r.get("r_at_3", 0.0) >= 1.0)
    r5_k = sum(1 for r in ans_records if r.get("r_at_5", 0.0) >= 1.0)

    ans_summary = summarize_answer_metrics(valid_records)

    return {
        "total_items": len(records),
        "infra_failed_items": len(records) - len(valid_records),
        "r_at_1": _rate_entry(r1_k, n_ans),
        "r_at_3": _rate_entry(r3_k, n_ans),
        "r_at_5": _rate_entry(r5_k, n_ans),
        "correct_refusal": _rate_entry(
            ans_summary["refusal_count_unanswerable"],
            ans_summary["unanswerable_count"],
        ),
        "false_refusal": _rate_entry(
            ans_summary["false_refusal_count"],
            ans_summary["answerable_count"],
        ),
        "citation_validity": _rate_entry(
            ans_summary["citation_validity_count"],
            ans_summary["citation_validity_total"],
        ),
        "parse_failures": _rate_entry(
            ans_summary["parse_failure_count"],
            ans_summary["total"],
        ),
    }


def compute_set_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute overall, table, and non-table metrics for a set of records."""
    table_records = [r for r in records if r.get("table") is True]
    non_table_records = [r for r in records if not r.get("table")]
    return {
        "overall": compute_subgroup_metrics(records),
        "table": compute_subgroup_metrics(table_records),
        "non_table": compute_subgroup_metrics(non_table_records),
    }


def _run_dataset(
    items: List[Dict[str, Any]],
    papers_dir: Path,
    raw_path: Path,
    llm: LLMClient,
    label: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Run all items in a dataset, saving raw results after each item and rerunning infra failures."""
    chunk_cache: Dict[str, List[Chunk]] = {}
    records: List[Dict[str, Any]] = []
    infra_failed_indices: List[int] = []

    def get_chunks(doc_name: str) -> List[Chunk]:
        if doc_name not in chunk_cache:
            pdf_path = papers_dir / doc_name
            if not pdf_path.exists():
                pdf_path = PROJECT_ROOT / doc_name
            doc_res = extract_text_from_pdf(pdf_path)
            chunk_cache[doc_name] = chunk_document(doc_res)
        return chunk_cache[doc_name]

    def save_raw() -> None:
        raw_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    total = len(items)
    for idx, item in enumerate(items):
        item_id = item["id"]
        chunks = get_chunks(item["document"])
        try:
            rec = evaluate_single_item(item, chunks, llm, top_k=5)
            print(
                f"[{label} {idx + 1}/{total}] {item_id}: "
                f"ans={rec['model_answerable']} r5={int(rec['r_at_5'])} "
                f"cits={rec['citations']} valid={rec['citations_valid']}",
                flush=True,
            )
        except Exception as exc:
            if not _is_infra_exception(exc):
                raise
            print(f"[{label} {idx + 1}/{total}] {item_id}: INFRA ERROR: {exc}", flush=True)
            rec = {
                "id": item_id,
                "document": item["document"],
                "question": item["question"],
                "expected_answerable": item["answerable"],
                "table": _is_table_item(item),
                "infra_error": str(exc),
            }
            infra_failed_indices.append(idx)
        records.append(rec)
        save_raw()

    rerun_ids: List[str] = []
    if infra_failed_indices:
        print(f"\nRerunning {len(infra_failed_indices)} infrastructure-failed items in {label}...", flush=True)
        for idx in infra_failed_indices:
            item = items[idx]
            item_id = item["id"]
            rerun_ids.append(item_id)
            chunks = get_chunks(item["document"])
            try:
                rec = evaluate_single_item(item, chunks, llm, top_k=5)
                rec["rerun_after_infra_failure"] = True
                records[idx] = rec
                print(f"[RERUN {label}] {item_id}: OK", flush=True)
            except Exception as exc:
                if not _is_infra_exception(exc):
                    raise
                records[idx]["infra_error"] = f"Retry failed: {exc}"
                print(f"[RERUN {label}] {item_id}: FAILED AGAIN: {exc}", flush=True)
            save_raw()

    return records, rerun_ids


def _build_markdown_summary(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Pre-Registered Baseline Evaluation Report")
    lines.append("")
    lines.append(f"- **Run Date (UTC):** {summary['run_date']}")
    lines.append(f"- **Git Commit:** `{summary['commit']}`")
    lines.append(f"- **Model:** `{summary['model']}`")
    lines.append(f"- **Old Dataset SHA-256:** `{summary['old_dataset_sha256']}`")
    lines.append(f"- **New Dataset SHA-256:** `{summary['new_dataset_sha256']}`")
    lines.append(f"- **Infrastructure Reruns (Old):** {summary['rerun_items']['old'] or 'None'}")
    lines.append(f"- **Infrastructure Reruns (New):** {summary['rerun_items']['new'] or 'None'}")
    lines.append("")

    for set_key, set_title in [
        ("old", "Old Set (`eval/dataset_all.json`)"),
        ("new", "New Set (`eval/new/dataset_new.json`)"),
        ("combined", "Combined (`old + new`)"),
    ]:
        lines.append(f"## {set_title}")
        lines.append("")
        lines.append("| Metric | Overall | Non-Table | Table |")
        lines.append("|---|---|---|---|")
        s = summary["metrics"][set_key]
        for metric_key, label in [
            ("r_at_1", "Passage R@1 (answerable)"),
            ("r_at_3", "Passage R@3 (answerable)"),
            ("r_at_5", "Passage R@5 (answerable)"),
            ("correct_refusal", "Correct Refusal (unanswerable)"),
            ("false_refusal", "False Refusal (answerable)"),
            ("citation_validity", "Citation Validity"),
            ("parse_failures", "Parse Failures"),
        ]:
            ov = _format_rate_entry(s["overall"][metric_key])
            nt = _format_rate_entry(s["non_table"][metric_key])
            tb = _format_rate_entry(s["table"][metric_key])
            lines.append(f"| {label} | {ov} | {nt} | {tb} |")
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Run pre-registered PaperTrail baseline evaluation.")
    parser.add_argument("--commit", required=True, type=str, help="Git commit hash for this baseline run")
    parser.add_argument("--out-dir", type=str, default="eval/baseline_v1", help="Output directory (default: eval/baseline_v1)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    # Step 2: Refuse to overwrite existing results
    result_files = ["raw_old.json", "raw_new.json", "summary.json", "summary.md"]
    if out_dir.exists() and any((out_dir / fname).exists() for fname in result_files):
        print(f"ERROR: Output directory already contains baseline results: {out_dir}", file=sys.stderr)
        return 1

    # Step 1: Check SHA-256 of eval/new/dataset_new.json; record old set SHA-256
    if not OLD_DATASET_PATH.exists():
        print(f"ERROR: Old dataset not found: {OLD_DATASET_PATH}", file=sys.stderr)
        return 1
    if not NEW_DATASET_PATH.exists():
        print(f"ERROR: New dataset not found: {NEW_DATASET_PATH}", file=sys.stderr)
        return 1

    old_bytes = OLD_DATASET_PATH.read_bytes()
    old_sha256 = hashlib.sha256(old_bytes).hexdigest()

    new_bytes = NEW_DATASET_PATH.read_bytes()
    new_sha256 = hashlib.sha256(new_bytes).hexdigest()
    if new_sha256 != EXPECTED_NEW_DATASET_SHA256:
        print(
            f"ERROR: eval/new/dataset_new.json SHA-256 mismatch!\n"
            f"  Expected: {EXPECTED_NEW_DATASET_SHA256}\n"
            f"  Actual:   {new_sha256}",
            file=sys.stderr,
        )
        return 1

    old_items: List[Dict[str, Any]] = json.loads(old_bytes.decode("utf-8"))
    new_items: List[Dict[str, Any]] = json.loads(new_bytes.decode("utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    llm = GeminiLLMClient(delay_between_calls=DEFAULT_CALL_DELAY)
    model_name = llm.model_name
    run_date = datetime.now(timezone.utc).isoformat()

    print(f"Starting baseline run (commit={args.commit}, model={model_name})")
    print(f"Old set: {len(old_items)} items (sha256={old_sha256})")
    print(f"New set: {len(new_items)} items (sha256={new_sha256})")

    old_records, old_reruns = _run_dataset(
        old_items, OLD_PAPERS_DIR, out_dir / "raw_old.json", llm, label="OLD"
    )
    new_records, new_reruns = _run_dataset(
        new_items, NEW_PAPERS_DIR, out_dir / "raw_new.json", llm, label="NEW"
    )
    combined_records = old_records + new_records

    summary: Dict[str, Any] = {
        "commit": args.commit,
        "model": model_name,
        "run_date": run_date,
        "old_dataset_sha256": old_sha256,
        "new_dataset_sha256": new_sha256,
        "rerun_items": {
            "old": old_reruns,
            "new": new_reruns,
        },
        "metrics": {
            "old": compute_set_metrics(old_records),
            "new": compute_set_metrics(new_records),
            "combined": compute_set_metrics(combined_records),
        },
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_text = _build_markdown_summary(summary)
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
