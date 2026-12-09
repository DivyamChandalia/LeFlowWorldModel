| model | spec | pass | wall push h20 | wall push true | valid | exit-share TV | jump ES/mean copy | recorded ES h1 | recorded ES h100 | held-out new ES | pi0 imagined success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WM0 | lewm:TA5_lewm_lam0.13 |  | 5.278 | 1.503 | 0.000 |  | 0.836 | 0.113 | 0.342 | 7.174 | 0.963 |
| A | lewm:TA5_lewm_lam0.13_ftdA | False | 3.173 | 1.503 | 0.000 |  | 0.836 | 0.112 | 0.252 | 0.571 | 0.581 |
| B | lewm:TA5_lewm_lam0.13_ftdB | False | 3.325 | 1.503 | 0.000 |  | 0.836 | 0.113 | 0.255 | 0.700 | 0.588 |

DF wall-correction pilot (fmjepa/teleport_ft.py, distillation anchor beta = 1.0), checks after fine-tuning, K = None. PASS = wall push at step 20 < 3.0 and valid >= WM0 - 0.05 and exit-share TV <= WM0 + 0.05 (encoder unchanged); winner = passing variant with the lower held-out new-episode ES (mean over 15 steps), tie -> B. Winner: None.
