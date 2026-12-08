| model | success | 95% interval | only this solved | only LeWM solved | McNemar p |
|---|---|---|---|---|---|
| LeWM (official) | 83.4% (417/500) | [79.9, 86.4] |  |  |  |
| seq-flow, λ = 0.11 | 82.4% (412/500) | [78.8, 85.5] | 45 | 50 | 0.6817 |
| seq-flow + DF, λ = 0.11 | 82.4% (412/500) | [78.8, 85.5] | 47 | 52 | 0.6879 |

LeWM's eval.py and protocol (external/le-wm/config/eval/pusht.yaml): 500 starts (seed 42), goal 25 steps ahead, budget 50, CEM 300 x 30, horizon 5, receding horizon 5; the same starts for every model.
