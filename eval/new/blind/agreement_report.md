# Blind Re-label Agreement Report (same person, re-labelled over time)

## Summary

- **Items evaluated:** 22
- **Answerable agreement:** 17/22 (77.3%) — 95% Wilson CI: [56.6%, 89.9%]
- **Page agreement (both Y):** 10/11 (90.9%) — 95% Wilson CI: [62.3%, 98.4%]
- **Disagreements:** 6

## Disagreeing Items

| Item | Dataset ID | Paper | Question | Old Label | My Label | Old Page | My Page |
|---:|---|---|---|---|---|---|---|
| 7 | `dlrm-01` | dlrm.pdf | Which deep learning frameworks does the released DLRM code support? | Y | N | 1 | - |
| 8 | `ddpm-08` | ddpm.pdf | Why do the authors fix the chain length at 1000 for every experiment? | Y | N | 5 | - |
| 12 | `ddpm-05` | ddpm.pdf | How are the divergence terms of the improved training bound evaluated, and what do they replace? | Y | N | 3 | - |
| 17 | `lora-10` | lora.pdf | How many parameters do the two RoBERTa model sizes in the GLUE experiments have? | Y | Y | 7 | 6 |
| 18 | `ddpm-10` | ddpm.pdf | What FID does the CIFAR10 model get when measured against the held-out split instead of the training images? | Y | N | 5 | - |
| 22 | `ddpm-06` | ddpm.pdf | Why can the term comparing the final noisy sample with the prior be dropped from training? | Y | N | 3 | - |

## Phrase Overlap (Report Only)

| Item | Dataset ID | Old Label | My Label | Phrase Overlap |
|---:|---|---|---|---|
| 1 | `lora-13` | Y | Y | 23.7% |
| 2 | `dlrm-11` | Y | Y | 32.6% |
| 3 | `dlrm-15` | Y | Y | 32.8% |
| 4 | `lora-u06` | N | N | N/A |
| 5 | `ddpm-11` | Y | Y | 29.2% |
| 6 | `creatine-06` | Y | Y | 88.2% |
| 7 | `dlrm-01` | Y | N | N/A |
| 8 | `ddpm-08` | Y | N | N/A |
| 9 | `rag-u04` | N | N | N/A |
| 10 | `ddpm-14` | Y | Y | 100.0% |
| 11 | `ddpm-13` | Y | Y | 43.3% |
| 12 | `ddpm-05` | Y | N | N/A |
| 13 | `dlrm-14` | Y | Y | 17.1% |
| 14 | `ddpm-u02` | N | N | N/A |
| 15 | `rag-09` | Y | Y | 22.2% |
| 16 | `rag-07` | Y | Y | 76.5% |
| 17 | `lora-10` | Y | Y | 0.0% |
| 18 | `ddpm-10` | Y | N | N/A |
| 19 | `dlrm-u01` | N | N | N/A |
| 20 | `lora-u04` | N | N | N/A |
| 21 | `lora-u07` | N | N | N/A |
| 22 | `ddpm-06` | Y | N | N/A |
