| model | spec | pass | wall push h20 | wall push true | valid | exit-share TV | jump ES/mean copy | recorded ES h1 | recorded ES h100 | held-out new ES | pi0 imagined success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WM0 | TA5_dfseqflow_lam0.16 |  | 5.642 | 1.503 | 0.810 | 0.103 | 0.502 | 0.064 | 0.173 | 5.489 | 1.000 |
| A | TA5_dfseqflow_lam0.16_ftdA | True | 2.625 | 1.503 | 0.803 | 0.134 | 0.510 | 0.048 | 0.164 | 1.721 | 0.444 |
| B | TA5_dfseqflow_lam0.16_ftdB | False | 3.256 | 1.503 | 0.824 | 0.117 | 0.502 | 0.053 | 0.141 | 2.752 | 0.500 |

DF wall-correction pilot (fmjepa/teleport_ft.py, distillation anchor beta = 1.0), checks after fine-tuning, K = 2. PASS = wall push at step 20 < 3.0 and valid >= WM0 - 0.05 and exit-share TV <= WM0 + 0.05 (encoder unchanged); winner = passing variant with the lower held-out new-episode ES (mean over 15 steps), tie -> B. Winner: A.
