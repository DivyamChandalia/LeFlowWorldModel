| model | decision accuracy | acc lo | acc hi | mean regret | regret lo | regret hi | value error | verr lo | verr hi | teleport route success (pred) | teleport route success (true) | detour success (pred) | detour success (true) | teleport route trapped (pred) | teleport route trapped (true) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.952 | 0.783 | 0.972 | 0.016 | 0.007 | 0.092 | 0.134 | 0.130 | 0.141 | 0.603 | 0.477 | 0.990 | 0.988 | 0.000 | 0.510 |
| LeWM + Gaussian noise | 0.966 | 0.859 | 0.979 | 0.013 | 0.007 | 0.057 | 0.120 | 0.116 | 0.126 | 0.776 | 0.477 | 1.000 | 0.988 | 0.098 | 0.510 |
| seq-flow K=2 | 0.986 | 0.986 | 0.993 | 0.002 | 0.001 | 0.002 | 0.022 | 0.019 | 0.027 | 0.440 | 0.477 | 0.998 | 0.988 | 0.531 | 0.510 |
| seq-flow K=4 | 0.979 | 0.979 | 0.986 | 0.003 | 0.002 | 0.003 | 0.025 | 0.020 | 0.030 | 0.434 | 0.477 | 0.995 | 0.988 | 0.553 | 0.510 |
| DF seq-flow K=2 | 0.986 | 0.986 | 0.993 | 0.002 | 0.001 | 0.002 | 0.028 | 0.024 | 0.032 | 0.416 | 0.477 | 0.999 | 0.988 | 0.564 | 0.510 |
| DF seq-flow K=4 | 0.986 | 0.986 | 0.993 | 0.002 | 0.001 | 0.002 | 0.022 | 0.018 | 0.027 | 0.431 | 0.477 | 0.998 | 0.988 | 0.559 | 0.510 |
| always teleport route | 0.317 |  |  | 0.322 |  |  |  |  |  |  |  |  |  |  |  |
| always detour | 0.683 |  |  | 0.119 |  |  |  |  |  |  |  |  |  |  |  |

Route choice in imagination (fmjepa/teleport_route.py). Tasks (1, 3, 4, 5), budgets 5-200 decisions (step 5): each model picks the route (OGBench oracle taking teleporters vs avoiding them) its own imagination predicts more successful within the budget. Regret = best true success - true success of the pick (mean over all 160 task x budget pairs); accuracy over the 145 pairs whose true successes differ by > 0.1; ties count half; 95% bootstrap intervals over starts. Value error = mean |predicted - true success| (5 tasks, both routes, all budgets). Success / trapped at 200 decisions, mean over tasks (1, 3, 4, 5). Truth: 100 real episodes per task.
