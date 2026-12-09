| arm | lambda | epoch | R2 ord | R2 land | err ord | err land | valid | exits/window | windows >=2 exits | ES/mean copy | ES/copy (per window) | exit-share TV | share (1,7) sealed | share (6,1) | share (6,10) | valid (masked) | windows >=2 exits (masked) | ES/copy (masked) | share (1,7) (masked) | valid (unmasked) | ES/copy (unmasked) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.130 | 10.000 | 1.000 | 1.000 | 0.025 | 0.021 | 0.077 | 0.660 | 0.012 | 0.690 | 2.302 | 0.598 | 0.911 | 0.070 | 0.019 | 0.000 | 0.000 | 3.438 | 0.000 | 0.105 | 2.372 |
| seq-flow | 0.160 | 10.000 | 1.000 | 1.000 | 0.019 | 0.007 | 0.980 | 2.977 | 1.000 | 0.514 | 1.634 | 0.034 | 0.347 | 0.311 | 0.342 | 0.947 | 0.875 | 2.685 | 0.729 | 0.974 | 1.279 |
| DF seq-flow | 0.160 | 10.000 | 1.000 | 1.000 | 0.019 | 0.007 | 0.982 | 2.980 | 1.000 | 0.514 | 1.756 | 0.036 | 0.348 | 0.302 | 0.350 | 0.962 | 0.883 | 2.983 | 0.757 | 0.984 | 1.432 |

True exits of the 256 VAL jump windows: (1,7) sealed 80, (6,1) 84, (6,10) 92. Errors in maze units (cell = 4). Branching protocol: marginal (post-jump actions of the conditioning block drawn from other jump windows); masked = those actions set to 0. ES/mean copy = mean energy score / mean copy distance (proper); ES/copy (per window) is improper.
