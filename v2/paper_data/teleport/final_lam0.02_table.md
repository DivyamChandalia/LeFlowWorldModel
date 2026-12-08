| arm | lambda | epoch | R2 ord | R2 land | err ord | err land | valid | exits/window | windows >=2 exits | ES/mean copy | ES/copy (per window) | exit-share TV | share (1,7) sealed | share (6,1) | share (6,10) | valid (masked) | windows >=2 exits (masked) | ES/copy (masked) | share (1,7) (masked) | valid (unmasked) | ES/copy (unmasked) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.130 | 10.000 | 1.000 | 1.000 | 0.025 | 0.021 | 0.077 | 0.660 | 0.012 | 0.690 | 2.302 | 0.598 | 0.911 | 0.070 | 0.019 | 0.000 | 0.000 | 3.438 | 0.000 | 0.105 | 2.372 |
| seq-flow | 0.020 | 10.000 | 1.000 | 1.000 | 0.024 | 0.147 | 0.333 | 1.105 | 0.109 | 0.667 | 2.011 | 0.666 | 0.978 | 0.020 | 0.002 | 0.737 | 0.148 | 2.884 | 0.985 | 0.314 | 1.872 |
| DF seq-flow | 0.020 | 10.000 | 1.000 | 1.000 | 0.039 | 0.128 | 0.352 | 1.520 | 0.473 | 0.596 | 2.036 | 0.516 | 0.829 | 0.047 | 0.124 | 0.825 | 0.312 | 3.191 | 0.959 | 0.340 | 1.867 |

True exits of the 256 VAL jump windows: (1,7) sealed 80, (6,1) 84, (6,10) 92. Errors in maze units (cell = 4). Branching protocol: marginal (post-jump actions of the conditioning block drawn from other jump windows); masked = those actions set to 0. ES/mean copy = mean energy score / mean copy distance (proper); ES/copy (per window) is improper.
