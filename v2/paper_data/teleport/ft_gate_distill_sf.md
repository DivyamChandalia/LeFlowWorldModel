| model | spec | pass | wall push h20 | wall push true | valid | exit-share TV | jump ES/mean copy | recorded ES h1 | recorded ES h100 | held-out new ES | pi0 imagined success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WM0 | TA5_seqflow_lam0.16 |  | 4.835 | 1.503 | 0.799 | 0.088 | 0.497 | 0.053 | 0.230 | 4.418 | 0.931 |
| A | TA5_seqflow_lam0.16_ftdA | True | 2.944 | 1.503 | 0.795 | 0.122 | 0.513 | 0.043 | 0.127 | 1.236 | 0.169 |
| B | TA5_seqflow_lam0.16_ftdB | False | 3.268 | 1.503 | 0.808 | 0.102 | 0.499 | 0.048 | 0.137 | 1.657 | 0.700 |

DF wall-correction pilot (fmjepa/teleport_ft.py, distillation anchor beta = 1.0), checks after fine-tuning, K = 2. PASS = wall push at step 20 < 3.0 and valid >= WM0 - 0.05 and exit-share TV <= WM0 + 0.05 (encoder unchanged); winner = passing variant with the lower held-out new-episode ES (mean over 15 steps), tie -> B. Winner: A.
