| model | success | 95% interval | only this solved | only LeWM solved | McNemar p |
|---|---|---|---|---|---|
| LeWM (official) | 94.0% (47/50) | [83.8, 97.9] |  |  |  |
| seq-flow, λ = 0.11 | 88.0% (44/50) | [76.2, 94.4] | 2 | 5 | 0.4531 |
| seq-flow + DF, λ = 0.11 | 80.0% (40/50) | [67.0, 88.8] | 1 | 8 | 0.0391 |

LeWM's eval.py and protocol (external/le-wm/config/eval/pusht.yaml): 50 starts (seed 42), goal 25 steps ahead, budget 50, CEM 300 x 30, horizon 5, receding horizon 5; the same starts for every model.
