# Baseline report (pre-registered, run once)

Plan: eval/PREREGISTRATION_BASELINE.md (written before the run).
Run: 2026-12-06, commit 5871a9054998198644c425ef49ec077d239783f1,
model gemini-3.5-flash-lite, BM25 top-5, current prompt.
Old set: 66 items, 3 papers (SHA-256 20ed03c7...5c24).
New set: 104 items, 5 papers (SHA-256 b03a2c96...342c, tag eval-new-v1).
No infrastructure reruns. 0 parse failures in 170 items.

## Results (count, rate, 95% Wilson interval)

| Metric | Old (66) | New (104) | Combined (170) |
|---|---|---|---|
| Passage R@1 (answerable) | 20/45, 44.4% [30.9, 58.8] | 36/69, 52.2% [40.6, 63.5] | 56/114, 49.1% [40.1, 58.2] |
| Passage R@3 (answerable) | 32/45, 71.1% [56.6, 82.3] | 51/69, 73.9% [62.5, 82.8] | 83/114, 72.8% [64.0, 80.1] |
| Passage R@5 (answerable) | 33/45, 73.3% [59.0, 84.0] | 57/69, 82.6% [72.0, 89.8] | 90/114, 79.0% [70.6, 85.4] |
| Correct refusal (unanswerable) | 19/21, 90.5% [71.1, 97.4] | 35/35, 100% [90.1, 100] | 54/56, 96.4% [87.9, 99.0] |
| False refusal (answerable) | 7/45, 15.6% [7.8, 28.8] | 8/69, 11.6% [6.0, 21.2] | 15/114, 13.2% [8.1, 20.6] |
| Citation validity (answered) | 40/40, 100% [91.2, 100] | 61/61, 100% [94.1, 100] | 101/101, 100% [96.3, 100] |

## Table vs non-table (new set only; the old set has no table items)

| Metric | Non-table | Table |
|---|---|---|
| R@1 | 35/63 | 1/6 |
| R@3 | 50/63 | 1/6 |
| R@5 | 52/63, 82.5% [71.4, 90.0] | 5/6, 83.3% [43.6, 97.0] |
| False refusal | 7/63 | 1/6 |

Only 6 table items: counts are given and no conclusion is drawn.

## Reading the results (by the pre-registered rule)

- Every old vs new difference has overlapping intervals, so all are
  inconclusive. I do not claim the system does better on the new set.
- R@1 (49.1%) is much lower than R@5 (79.0%) on the combined set: the
  right passage is often retrieved but not ranked first.
- 24 of 114 answerable items (21.1%) have no evidence in the top 5, and
  15 of 114 (13.2%) were refused.
- Citation validity means: among items the model answered with citations,
  every cited chunk id is one of the 5 retrieved chunks. It checks that the
  ids exist in the retrieved set. It does not check that the cited passage
  supports the answer, so it is not a measure of answer correctness.

## Limitations

- Labels on the new set were drafted by an AI and checked by a script and
  spot-checks. One blind re-label of 22 items by the same person after
  7 days: answerable agreement 17/22, page agreement 10/11.
- The six disagreeing items were removed, which may make the set easier.
- Narrow paper mix (4 ML papers + 1 nutrition review); small sets.
- 100% correct refusal on the new set may reflect how its unanswerable
  questions were written (topics clearly absent from the paper). The
  lower bound of the interval is 90.1%.
- A single run; LLM outputs can vary between runs.
- Citation validity is an id check only. A separate citation-grounding
  metric exists in src/metrics.py but is not reported here.
- By design of the answerer, an answer whose citations are all outside the
  retrieved set is converted to a refusal, so such cases appear in the
  refusal counts and not as invalid citations.