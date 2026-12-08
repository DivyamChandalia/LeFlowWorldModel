| model | gamma | picks t1/t3/t4/t5 | mean regret | regret lo | regret hi | regret t1/t3/t4/t5 |
|---|---|---|---|---|---|---|
| true best route | 0.950 | teleport/teleport/teleport/teleport |  |  |  |  |
| LeWM | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| LeWM + Gaussian noise | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=2 | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=4 | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=2 | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=4 | 0.950 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| always teleport route | 0.950 |  | 0.000 |  |  |  |
| always detour | 0.950 |  | 0.182 |  |  |  |
| true best route | 0.980 | detour/teleport/teleport/teleport |  |  |  |  |
| LeWM | 0.980 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| LeWM + Gaussian noise | 0.980 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=2 | 0.980 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.019 | 0.000/0.000/0.000/0.000 |
| seq-flow K=4 | 0.980 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.019 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=2 | 0.980 | detour/detour/teleport/teleport | 0.019 | 0.000 | 0.019 | 0.000/0.077/0.000/0.000 |
| DF seq-flow K=4 | 0.980 | detour/teleport/teleport/teleport | 0.000 | 0.000 | 0.019 | 0.000/0.000/0.000/0.000 |
| always teleport route | 0.980 |  | 0.022 |  |  |  |
| always detour | 0.980 |  | 0.115 |  |  |  |
| true best route | 0.990 | detour/detour/teleport/teleport |  |  |  |  |
| LeWM | 0.990 | detour/teleport/teleport/teleport | 0.029 | 0.029 | 0.032 | 0.000/0.118/0.000/0.000 |
| LeWM + Gaussian noise | 0.990 | detour/teleport/teleport/teleport | 0.029 | 0.029 | 0.029 | 0.000/0.118/0.000/0.000 |
| seq-flow K=2 | 0.990 | detour/detour/detour/detour | 0.002 | 0.002 | 0.002 | 0.000/0.000/0.001/0.008 |
| seq-flow K=4 | 0.990 | detour/detour/teleport/detour | 0.002 | 0.002 | 0.002 | 0.000/0.000/0.000/0.008 |
| DF seq-flow K=2 | 0.990 | detour/detour/detour/detour | 0.002 | 0.002 | 0.002 | 0.000/0.000/0.001/0.008 |
| DF seq-flow K=4 | 0.990 | detour/detour/detour/detour | 0.002 | 0.002 | 0.002 | 0.000/0.000/0.001/0.008 |
| always teleport route | 0.990 |  | 0.087 |  |  |  |
| always detour | 0.990 |  | 0.002 |  |  |  |
| true best route | 0.995 | detour/detour/detour/detour |  |  |  |  |
| LeWM | 0.995 | detour/teleport/teleport/detour | 0.117 | 0.117 | 0.117 | 0.000/0.266/0.204/0.000 |
| LeWM + Gaussian noise | 0.995 | detour/teleport/teleport/detour | 0.117 | 0.117 | 0.117 | 0.000/0.266/0.204/0.000 |
| seq-flow K=2 | 0.995 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=4 | 0.995 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=2 | 0.995 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=4 | 0.995 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| always teleport route | 0.995 |  | 0.252 |  |  |  |
| always detour | 0.995 |  | 0.000 |  |  |  |
| true best route | 0.999 | detour/detour/detour/detour |  |  |  |  |
| LeWM | 0.999 | detour/teleport/teleport/detour | 0.219 | 0.219 | 0.219 | 0.000/0.417/0.459/0.000 |
| LeWM + Gaussian noise | 0.999 | detour/teleport/teleport/detour | 0.219 | 0.219 | 0.219 | 0.000/0.417/0.459/0.000 |
| seq-flow K=2 | 0.999 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=4 | 0.999 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=2 | 0.999 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=4 | 0.999 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| always teleport route | 0.999 |  | 0.450 |  |  |  |
| always detour | 0.999 |  | 0.000 |  |  |  |
| true best route | 1.000 | detour/detour/detour/detour |  |  |  |  |
| LeWM | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.125 | 0.000/0.000/0.000/0.000 |
| LeWM + Gaussian noise | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.057 | 0.000/0.000/0.000/0.000 |
| seq-flow K=2 | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| seq-flow K=4 | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=2 | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| DF seq-flow K=4 | 1.000 | detour/detour/detour/detour | 0.000 | 0.000 | 0.000 | 0.000/0.000/0.000/0.000 |
| always teleport route | 1.000 |  | 0.510 |  |  |  |
| always detour | 1.000 |  | 0.000 |  |  |  |

POST HOC (score chosen after the pre-registered route-choice results in route_choice): per task (1, 3, 4, 5) each model picks the route with the higher predicted expected discounted success E[gamma^T 1(goal by 200 decisions)], T = decisions to the goal; regret = best true value - true value of the pick, mean over the 4 tasks. gamma = 0.995 is the actor-critic's discount; gamma = 1 = success by the limit. 95% bootstrap intervals over starts; truth = the real episodes.
