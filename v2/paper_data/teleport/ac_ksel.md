| arm | K | chosen | jump ES/mean copy | valid | windows >=2 exits | exit-share TV | rollout ES h1 | rollout ES h5 | rollout ES h10 | rollout ES h15 | copy h15 | ms/step (B 1024) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | - | True | 0.836 | 0.000 | 0.000 |  | 0.244 | 0.538 | 0.441 | 0.616 | 6.469 | 16.513 |
| seq-flow | 1 | False | 0.609 | 0.044 | 0.060 | 0.418 | 0.162 | 0.527 | 0.605 | 0.830 | 6.469 | 18.817 |
| seq-flow | 2 | True | 0.497 | 0.799 | 0.998 | 0.088 | 0.115 | 0.451 | 0.445 | 0.588 | 6.469 | 37.150 |
| seq-flow | 4 | False | 0.490 | 0.961 | 0.999 | 0.056 | 0.120 | 0.456 | 0.457 | 0.624 | 6.469 | 75.370 |
| seq-flow | 8 | False | 0.489 | 0.962 | 0.998 | 0.039 | 0.128 | 0.454 | 0.471 | 0.646 | 6.469 | 149.592 |
| seq-flow | 16 | False | 0.492 | 0.956 | 0.998 | 0.024 | 0.133 | 0.464 | 0.496 | 0.706 | 6.469 | 296.745 |
| seq-flow | 32 | False | 0.493 | 0.953 | 0.998 | 0.019 | 0.179 | 0.658 | 0.817 | 1.024 | 6.469 | 576.465 |
| DF seq-flow | 1 | False | 0.612 | 0.054 | 0.066 | 0.478 | 0.159 | 0.489 | 0.535 | 0.737 | 6.469 | 17.326 |
| DF seq-flow | 2 | True | 0.502 | 0.810 | 0.998 | 0.103 | 0.140 | 0.427 | 0.420 | 0.559 | 6.469 | 33.513 |
| DF seq-flow | 4 | False | 0.498 | 0.964 | 0.999 | 0.065 | 0.144 | 0.443 | 0.413 | 0.564 | 6.469 | 66.296 |
| DF seq-flow | 8 | False | 0.493 | 0.965 | 0.998 | 0.044 | 0.151 | 0.460 | 0.436 | 0.600 | 6.469 | 131.328 |
| DF seq-flow | 16 | False | 0.493 | 0.961 | 0.998 | 0.030 | 0.172 | 0.470 | 0.448 | 0.627 | 6.469 | 266.073 |
| DF seq-flow | 32 | False | 0.494 | 0.958 | 0.998 | 0.022 | 0.205 | 0.599 | 0.719 | 0.929 | 6.469 | 535.546 |

K selection rule (fixed before results): smallest K within 2% of the best K on both the jump-window ES / mean copy and the rollout ES at step 15. VAL data. ES in maze units (rollout) or relative to the mean copy distance (jump windows).
