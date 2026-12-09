| model | spec | pass | wall push h20 | wall push true | valid | exit-share TV | jump ES/mean copy | recorded ES h1 | recorded ES h100 | held-out new ES | pi0 imagined success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WM0 | TA5_dfseqflow_lam0.16 |  | 5.642 | 1.503 | 0.810 | 0.103 | 0.502 | 0.064 | 0.173 | 5.489 | 1.000 |
| A | TA5_dfseqflow_lam0.16_ftA | False | 2.540 | 1.503 | 0.809 | 0.201 | 0.531 | 0.041 | 0.168 | 1.055 | 0.419 |
| B | TA5_dfseqflow_lam0.16_ftB | False | 3.063 | 1.503 | 0.831 | 0.132 | 0.505 | 0.048 | 0.150 | 2.503 | 0.456 |

DF wall-correction pilot (fmjepa/teleport_ft.py), checks after fine-tuning, K = 2. PASS = wall push at step 20 < 3.0 and valid >= WM0 - 0.05 and exit-share TV <= WM0 + 0.05 (encoder unchanged); winner = passing variant with the lower held-out new-episode ES (mean over 15 steps), tie -> B. Winner: None.
