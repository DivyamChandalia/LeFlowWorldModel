| policy | updates | episodes | real success | ci lo | ci hi | teleport | trapped | imagined success | per task |
|---|---|---|---|---|---|---|---|---|---|
| pi0 (WM0) | 3750 | 200 | 0.295 | 0.236 | 0.362 | 0.495 | 0.230 | 0.919 | 0.30/0.62/0.35/0.20/0.00 |
| pi0 (WM0) | 7500 | 200 | 0.220 | 0.168 | 0.282 | 0.505 | 0.210 | 0.969 | 0.38/0.00/0.35/0.38/0.00 |
| pi0 (WM0) | 11250 | 200 | 0.285 | 0.227 | 0.351 | 0.540 | 0.200 | 0.950 | 0.38/0.10/0.53/0.42/0.00 |
| pi0 (WM0) | 15000 | 500 | 0.212 | 0.178 | 0.250 | 0.504 | 0.236 | 0.963 | 0.34/0.00/0.48/0.24/0.00 |
| pi1 (WM1) | 3750 | 200 | 0.475 | 0.407 | 0.544 | 0.000 | 0.000 | 0.956 | 0.00/0.85/0.65/0.88/0.00 |
| pi1 (WM1) | 7500 | 200 | 0.455 | 0.387 | 0.524 | 0.000 | 0.000 | 0.988 | 0.00/1.00/0.95/0.33/0.00 |
| pi1 (WM1) | 11250 | 200 | 0.455 | 0.387 | 0.524 | 0.000 | 0.000 | 0.637 | 0.00/1.00/1.00/0.28/0.00 |
| pi1 (WM1) | 15000 | 500 | 0.200 | 0.167 | 0.237 | 0.000 | 0.000 | 0.975 | 0.00/1.00/0.00/0.00/0.00 |

Seq-flow actor-critic before (pi0, offline WM0) and after one round of real-data correction (pi1, WM1 = winner of ft_gate), same recipe and seeds; real checks on OGBench's 5 tasks (40 episodes per task mid-training, 100 at 15,000), imagined = same policy inside its own model.
