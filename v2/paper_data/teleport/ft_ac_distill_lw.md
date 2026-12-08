| policy | updates | episodes | real success | ci lo | ci hi | teleport | trapped | imagined success | per task |
|---|---|---|---|---|---|---|---|---|---|
| pi0 (WM0) | 3750 | 200 | 0.075 | 0.046 | 0.120 | 0.200 | 0.050 | 0.988 | 0.38/0.00/0.00/0.00/0.00 |
| pi0 (WM0) | 7500 | 200 | 0.195 | 0.146 | 0.255 | 0.465 | 0.185 | 1.000 | 0.38/0.00/0.50/0.10/0.00 |
| pi0 (WM0) | 11250 | 200 | 0.165 | 0.120 | 0.223 | 0.460 | 0.220 | 1.000 | 0.38/0.00/0.28/0.17/0.00 |
| pi0 (WM0) | 15000 | 500 | 0.160 | 0.130 | 0.195 | 0.400 | 0.174 | 0.981 | 0.34/0.00/0.46/0.00/0.00 |
| pi1 (WM1) | 3750 | 200 | 0.145 | 0.103 | 0.200 | 0.200 | 0.050 | 0.806 | 0.35/0.38/0.00/0.00/0.00 |
| pi1 (WM1) | 7500 | 200 | 0.285 | 0.227 | 0.351 | 0.200 | 0.080 | 0.981 | 0.60/0.82/0.00/0.00/0.00 |
| pi1 (WM1) | 11250 | 200 | 0.350 | 0.287 | 0.418 | 0.315 | 0.150 | 0.794 | 0.53/0.95/0.00/0.28/0.00 |
| pi1 (WM1) | 15000 | 500 | 0.364 | 0.323 | 0.407 | 0.398 | 0.194 | 0.825 | 0.37/0.98/0.17/0.30/0.00 |

LeWM actor-critic before (pi0, offline WM0) and after one round of real-data correction (pi1, WM1 = variant A, which did NOT pass ft_gate; trained anyway by the user's decision, a recorded deviation from the pre-set rule), same recipe and seeds; real checks on OGBench's 5 tasks (40 episodes per task mid-training, 100 at 15,000), imagined = same policy inside its own model.
