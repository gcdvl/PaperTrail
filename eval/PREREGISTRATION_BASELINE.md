# Baseline pre-registration (written before the new set is frozen and before any run)

Date written: 2026-12-05

## Question
How does the current default PaperTrail pipeline perform on the frozen
old set and the frozen new set? This is a descriptive baseline, with
no target score.

## System (fixed, no changes before the run)
- Retrieval: BM25, top-5
- Prompt: current prompt as committed at the baseline commit
- Answerer: Gemini, model from GEMINI_MODEL (gemini-3.5-flash-lite)
- Recorded at run time: git commit hash, SHA-256 of both datasets,
  model name, run date

## Data
- Old set: eval/dataset_all.json (66 items, frozen)
- New set: eval/new/dataset_new.json after the blind re-label removals
  and the freeze (tag eval-new-v1)
- Combined: old + new

## Procedure
- Run the pipeline ONCE per set.
- If a run fails for infrastructure reasons (rate limit, network), rerun
  only the failed items with the same settings and note it in the report.
- No change to retrieval, prompt, chunking or data after seeing results.

## Metrics (all reported, including bad ones)
- Passage recall R@1, R@3, R@5 (answerable items)
- Correct refusal rate (unanswerable items)
- False refusal rate (answerable items)
- Citation validity
- Table items vs non-table items, reported separately
- 95% Wilson intervals on every rate

## Interpretation rules
- Old vs new differences are called real only if the Wilson intervals
  do not overlap. Otherwise they are called inconclusive.
- Table subgroup is small (about 6 items on the new set): report counts,
  no conclusions.
- Regressions and failures are reported in the same table as successes.
- Limitations stay in the README (AI-drafted labels, no second labeller,
  narrow paper mix, small sets).