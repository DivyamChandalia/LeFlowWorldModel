| policy | updates | K | success | ci lo | ci hi | task 1 | task 2 | task 3 | task 4 | task 5 | teleport | trapped | success if teleported | steps to success | exits (1,7)/(6,1)/(6,10) | imagined success | imagined jump |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 15000 |  | 0.160 | 0.130 | 0.195 | 0.340 | 0.000 | 0.460 | 0.000 | 0.000 | 0.400 | 0.174 | 0.400 | 71.138 | 87/89/79 | 0.981 | 1.000 |
| seq-flow | 15000 | 2 | 0.212 | 0.178 | 0.250 | 0.340 | 0.000 | 0.480 | 0.240 | 0.000 | 0.504 | 0.236 | 0.421 | 67.943 | 118/86/100 | 0.963 | 1.000 |
| seq-flow K=4 | 15000 | 4 | 0.122 | 0.096 | 0.154 | 0.000 | 0.000 | 0.410 | 0.200 | 0.000 | 0.302 | 0.180 | 0.404 | 51.475 | 90/75/61 | 0.850 | 1.000 |
| DF seq-flow | 15000 | 2 | 0.406 | 0.364 | 0.450 | 0.370 | 0.980 | 0.460 | 0.220 | 0.000 | 0.496 | 0.228 | 0.423 | 153.557 | 114/96/97 | 1.000 | 0.863 |
| DF seq-flow K=4 | 15000 | 4 | 0.148 | 0.120 | 0.182 | 0.230 | 0.000 | 0.290 | 0.220 | 0.000 | 0.400 | 0.192 | 0.370 | 70.000 | 96/79/81 | 0.994 | 0.994 |
| oracle, avoids teleporters |  |  | 0.990 | 0.977 | 0.996 | 1.000 | 1.000 | 0.950 | 1.000 | 1.000 | 0.000 | 0.000 |  | 370.396 | 0/0/0 |  |  |
| oracle, takes teleporters |  |  | 0.582 | 0.538 | 0.624 | 0.470 | 1.000 | 0.490 | 0.460 | 0.490 | 0.800 | 0.408 | 0.477 | 198.670 | 204/209/192 |  |  |

Real-environment success on OGBench pointmaze-teleport tasks 1-5 (100 episodes per task, seeds shared by all rows; 95% Wilson interval). teleport = episodes that entered a teleporter; trapped = episodes that ended in the sealed (1,7) room; imagined = the same policy inside its own world model from the same start frames.
