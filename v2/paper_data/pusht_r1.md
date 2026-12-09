| lambda | step | latent_std | sigreg | pred_loss | effective_rank | probe_agent_R2 | probe_block_R2 | probe_angle_R2 |
|---|---|---|---|---|---|---|---|---|
| 0.0001 | 3000 | 0.0025 | 51.473 | 1e-05 | 135.88 | 0.1983 | 0.2051 | 0.1046 |
| 0.001 | 3000 | 0.0028 | 51.462 | 1e-05 | 134.97 | 0.1948 | 0.1992 | 0.1094 |
| 0.01 | 3000 | 1.0255 | 9.151 | 0.0164 | 9.28 | 0.7176 | 0.8565 | 0.2012 |
| 0.11 | 3000 | 0.9891 | 2.184 | 0.06998 | 53.54 | 0.6491 | 0.8424 | 0.3188 |

R1 at LeWM's scale: seq-flow on LeWM's Push-T data, the screen's command and learning-rate schedule (2 epochs), stopped after 3,000 steps (experiments/v2/r1_pusht.sh; 2080 Ti, float32, activation checkpointing). Latent std, SIGReg statistic and prediction loss: the last logged training step; effective rank (RankMe) and linear probes: the evaluation at the end of the run.
