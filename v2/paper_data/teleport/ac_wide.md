| policy | stage | pairs | success | ci_lo | ci_hi | success, teleporter on oracle route (n=160) | success, no teleporter on oracle route (n=340) | entered teleporter | ends in trap |
|---|---|---|---|---|---|---|---|---|---|
| oracle avoiding teleporters | reference | 500 | 0.964 | 0.9438 | 0.9771 | 0.975 | 0.9588 | 0.0 | 0.0 |
| oracle taking teleporters | reference | 500 | 0.778 | 0.7395 | 0.8122 | 0.3937 | 0.9588 | 0.32 | 0.186 |
| LeWM | before correction | 500 | 0.404 | 0.3619 | 0.4476 | 0.2188 | 0.4912 | 0.124 | 0.04 |
| seq-flow | before correction | 500 | 0.472 | 0.4286 | 0.5158 | 0.2812 | 0.5618 | 0.128 | 0.064 |
| DF seq-flow | before correction | 500 | 0.378 | 0.3366 | 0.4213 | 0.1688 | 0.4765 | 0.136 | 0.07 |
| LeWM | after correction | 500 | 0.618 | 0.5747 | 0.6595 | 0.225 | 0.8029 | 0.138 | 0.078 |
| seq-flow | after correction | 500 | 0.762 | 0.7228 | 0.7972 | 0.4188 | 0.9235 | 0.0 | 0.0 |
| DF seq-flow | after correction | 500 | 0.83 | 0.7946 | 0.8604 | 0.55 | 0.9618 | 0.046 | 0.02 |

Real-maze success on 500 random start-goal pairs (fmjepa/teleport_ac_wide.py): open cells other than the sealed cell and the teleporter cells, a safe route of >= 2 cells, pair seed 0, one episode per pair (seed 300000 + pair), the same for every row; 200 decisions; 95% Wilson intervals over pairs. Policies: the final (15,000-update) actor-critics before and after one round of real-data correction, CPU float32. Paired tests on the same pairs:

- df_pi0 vs lewm_pi0: only df_pi0 20, only lewm_pi0 33, McNemar p 0.0984
- seqflow_pi0 vs lewm_pi0: only seqflow_pi0 62, only lewm_pi0 28, McNemar p 0.0004
- df_pi1 vs lewm_pi1: only df_pi1 117, only lewm_pi1 11, McNemar p 0.0000
- seqflow_pi1 vs lewm_pi1: only seqflow_pi1 94, only lewm_pi1 22, McNemar p 0.0000
- df_pi1 vs df_pi0: only df_pi1 238, only df_pi0 12, McNemar p 0.0000
