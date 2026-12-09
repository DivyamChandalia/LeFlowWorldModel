| model | success | 95% interval | only this solved | only LeWM solved | McNemar p |
|---|---|---|---|---|---|
| LeWM (official) | 83.4% (417/500) | [79.9, 86.4] |  |  |  |
| seq-flow, λ = 0.11 | 82.8% (414/500) | [79.2, 85.9] | 42 | 45 | 0.8304 |
| seq-flow + DF, λ = 0.11 | 83.4% (417/500) | [79.9, 86.4] | 49 | 49 | 1.0 |

LeWM's eval.py and protocol (external/le-wm/config/eval/pusht.yaml): 500 starts (seed 42), goal 25 steps ahead, budget 50, CEM 300 x 30, horizon 5, receding horizon 5; the same starts for every model.
