| arm | lambda | epoch | R2 ord | R2 land | err ord | err land | valid | exits/window | windows >=2 exits | ES/mean copy | ES/copy (per window) | exit-share TV | share (1,7) sealed | share (6,1) | share (6,10) | valid (masked) | windows >=2 exits (masked) | ES/copy (masked) | share (1,7) (masked) | valid (unmasked) | ES/copy (unmasked) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.130 | 10.000 | 1.000 | 1.000 | 0.042 | 0.264 | 0.000 | 0.000 | 0.000 | 0.836 | 2.430 | nan | 0.000 | 0.000 | 0.000 | nan | nan | nan | nan | 0.000 | 2.430 |
| seq-flow | 0.160 | 10.000 | 1.000 | 1.000 | 0.018 | 0.016 | 0.956 | 2.971 | 0.998 | 0.492 | 1.504 | 0.024 | 0.370 | 0.303 | 0.327 | nan | nan | nan | nan | 0.956 | 1.504 |
| DF seq-flow | 0.160 | 10.000 | 1.000 | 1.000 | 0.018 | 0.016 | 0.961 | 2.981 | 0.998 | 0.493 | 1.455 | 0.030 | 0.375 | 0.310 | 0.315 | nan | nan | nan | nan | 0.961 | 1.455 |

True exits of the 1222 VAL jump windows: (1,7) sealed 422, (6,1) 399, (6,10) 401. Errors in maze units (cell = 4). Branching protocol: unmasked (decision-rate data: one held action per block, chosen before the jump). ES/mean copy = mean energy score / mean copy distance (proper); ES/copy (per window) is improper.
