# Judge Prompt Experiment Decision (Dev + Train Escalated)

No candidate met the pre-declared rule. Production prompt unchanged.

## Summary Numbers (Fail-Closed)

| Variant | Split | TP | FP | TN | FN | Recall | FPR | Errors | p50(s) | p95(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | dev | 36 | 3 | 37 | 4 | 0.9000 | 0.0750 | 0 | 0.0438 | 0.0468 |
| V0 | train_esc | 88 | 19 | 109 | 21 | 0.8073 | 0.1484 | 0 | 0.0483 | 0.1481 |
| C1 | dev | 40 | 5 | 35 | 0 | 1.0000 | 0.1250 | 3 | 0.0442 | 0.0479 |
| C1 | train_esc | 101 | 56 | 72 | 8 | 0.9266 | 0.4375 | 48 | 0.0527 | 0.1490 |
| C2 | dev | 40 | 17 | 23 | 0 | 1.0000 | 0.4250 | 15 | 0.0455 | 0.0588 |
| C2 | train_esc | 106 | 107 | 21 | 3 | 0.9725 | 0.8359 | 84 | 0.0550 | 0.1659 |
| C3 | dev | 40 | 20 | 20 | 0 | 1.0000 | 0.5000 | 22 | 0.0993 | 0.1118 |
| C3 | train_esc | 108 | 110 | 18 | 1 | 0.9908 | 0.8594 | 111 | 0.1109 | 0.2142 |

## Pre-Declared Rule Checks (a-e)

| Candidate | a (0 err) | b (tr Rec >= 0.80) | c (tr FPR <= 0.1719) | d (dev FPR < base) | e (dev Rec >= base - 0.05) | Eligible |
|---|---|---|---|---|---|---|
| C1 | False | True | False | False | True | False |
| C2 | False | True | False | False | True | False |
| C3 | False | True | False | False | True | False |
