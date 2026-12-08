# Teleport: data and λ screen (v2)

Scope: OGBench point-maze teleport data at LeWM-like scale → 2-epoch λ screen for LeWM (its own `train.py`) and
seq-flow → λ per arm by RBF position probes. No final 10-epoch training, planning or actor-critic.
Registry (job names → runs, exact commands): `experiments/v2/teleport/runs.tsv`.
Written from the teleport agent's final report (2026-12-06, ~11:05 IST); subagents can't write report files.

## Data
| | rows | episodes | teleports | exits (sealed (1,7) / (6,1) / (6,10)) | rows trapped in (1,7) | episodes with a teleport |
|---|---|---|---|---|---|---|
| navigate (train) | 1,001,000 | 1,000 | 1,025 | 365 / 335 / 325 | 254,570 (25.4%) | 531 |
| stitch (train) | 1,005,000 | 5,000 | 1,718 | 572 / 566 / 580 | 108,069 (10.8%) | 1,195 |
| navigate-val | 100,100 | 100 | 118 | 32 / 43 / 43 | 18,491 | 56 |
| stitch-val | 100,500 | 500 | 172 | 57 / 59 / 56 | 11,758 | 119 |

- Source: OGBench's own `pointmaze-teleport-{navigate,stitch}-v0` (+ `-val`), 44 MB in `home/.ogbench/data`.
  TRAIN = navigate + stitch: 2,006,000 rows and 2,743 teleports, above the 2,000 threshold, so no own generator.
  VAL = the `-val` files: 200,600 rows, 290 teleports.
- Teleport = a jump of more than 2 units between consecutive `qpos` within an episode. Exit = the out-pad nearest the next `qpos`.
- Rendered at 64×64 from qpos/qvel with `vpointmaze`'s agent-tracking `back` camera (`fmjepa/render_teleport_h5.py`).
  Official `pusht_expert_train.h5` layout plus `teleport`, `exit_idx` and `trapped` columns.
  Files: `home/.stable_worldmodel/datasets/pointmaze_teleport_{train,val}.h5` (13.8 / 1.4 GB). **Deleted 2026-12-07**
  (the user, to free space; superseded by the decision-rate `pointmaze_teleport_ar5_*` data). Their results stay
  (`v2/runs/teleport`, `v2/probes`, this report); to redo any evaluation on them, rebuild first with the CPU job above
  (`fmjepa/render_teleport_h5.py`, same render settings). `pointmaze_teleport_counts.json` was kept.
  LeWM's 90/10 window split gives 1,702,801 / 189,199 windows, 13,303 steps per epoch.
- Model input: 64 px resized to 112 px for both arms (ViT-tiny/14, 64 tokens).
- Rendering decisions:
  - The cluster image has no libEGL, and conda-forge's Mesa 26 has no OSMesa. Frames come from Mesa's software EGL
    (llvmpipe) in a repo-local env `home/glenv`:
    `LD_LIBRARY_PATH=home/glenv/lib MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 __EGL_VENDOR_LIBRARY_DIRS=home/glenv/share/glvnd/egl_vendor.d XDG_RUNTIME_DIR=/dev/shm`.
  - **Shadow map 512²** (MuJoCo's default 4096² made software rendering ~0.18 s/frame); recorded in the h5 `render`
    attribute. **Later renders (planning, evaluation) must use the same backend and shadow size.**
  - CPU-only job `alabasta` (32 CPUs, 50 min).
  - Earlier attempts on a 2080 Ti (`skypiea`): no libEGL, then no OSMesa, then software EGL with the GPU idle
    (eviction risk), cancelled.

## λ screen
- One A6000 job, `zou` on node4: 8 runs packed. λ ∈ {0.02, 0.04, 0.09, 0.13} × {LeWM, seq-flow}, 2 epochs
  (26,606 steps), batch 128, training file staged in RAM (`LOCAL_DATASET_DIR`). Total 4 h 41 min.
- LeWM: `external/le-wm/train.py` (commit 8edfeb3), Hydra overrides only: `data=teleport` (new
  `config/train/data/teleport.yaml`), `img_size=112`, `loss.sigreg.weight=λ`, `trainer.max_epochs=2`,
  `num_workers=1`, `++wandb.enabled=false` (it already exists via `launcher/local.yaml`, so it must be `++`),
  `+trainer.default_root_dir=v2/runs/teleport/<run>`.
  - Loss curves: stable-pretraining's `Manager` installs its own CSV logger, so the main session's CSVLogger patch
    (`lewm_csvlogger.patch`) had no effect and has been reverted; `external/le-wm/train.py` is unmodified again.
    The Manager's `metrics.csv` (columns `fit/*`, `validate/*`) was copied from
    `home/.cache/stable-pretraining/runs/…` to `v2/runs/teleport/tele_lewm_lam*/csv_logs/version_0/`.
  - Checkpoints: `home/.stable_worldmodel/checkpoints/tele_lewm_lam*/weights_epoch_{1,2}.pt`.
- seq-flow: the Push-T screen flags plus `--data lewm_teleport --epochs 2 --val_every 1000 --ckpt_every 5000 --save`
  (no DF). Logs in `v2/runs/teleport/T_seqflow_lam*/`.

## λ selection (fixed before results) and results
- **Probe:** RBF kernel ridge from frozen latents to agent (x, y), fit on 8,000 TRAIN frames, tested on 4,000 ordinary
  and 290 landing VAL frames. **Score = mean of R² on ordinary and landing frames.**
- **Branching:** 256 VAL jump windows (true exits 80/84/92). seq-flow 16 samples × 16 Euler steps, LeWM its single
  prediction, both decoded by their own probe. Post-jump actions zeroed ("masked", primary) or left in.

| arm | λ | score | R² ord | R² land | err ord | err land | valid (masked) | exits/window | windows ≥2 exits | ES/copy (masked) | valid (unmasked) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.02 | 0.99996 | 0.99997 | 0.99994 | 0.021 | 0.126 | 0.012 | 0.01 | 0.00 | 3.058 | 0.047 |
| LeWM | 0.04 | 0.99999 | 0.99998 | 0.99999 | 0.019 | 0.041 | 0.004 | 0.00 | 0.00 | 2.984 | 0.027 |
| LeWM | 0.09 | 0.99999 | 0.99998 | 1.00000 | 0.021 | 0.023 | 0.020 | 0.02 | 0.00 | 3.064 | 0.035 |
| LeWM | 0.13 | 0.99999 | 0.99999 | 1.00000 | 0.020 | 0.018 | 0.023 | 0.02 | 0.00 | 3.258 | 0.031 |
| seq-flow | 0.02 | 1.00000 | 1.00000 | 1.00000 | 0.015 | 0.011 | 0.960 | 2.89 | 0.99 | 2.204 | 0.966 |
| seq-flow | 0.04 | 1.00000 | 0.99999 | 1.00000 | 0.015 | 0.010 | 0.961 | 2.85 | 0.98 | 2.243 | 0.976 |
| seq-flow | 0.09 | 1.00000 | 0.99999 | 1.00000 | 0.019 | 0.012 | 0.937 | 2.80 | 0.98 | 2.384 | 0.965 |
| seq-flow | 0.13 | 0.99999 | 0.99999 | 1.00000 | 0.020 | 0.007 | 0.943 | 2.88 | 0.98 | 2.219 | 0.957 |

(errors in maze units; one cell = 4)

- **Branching:** seq-flow puts 94–96% of its samples on a real exit and covers nearly all three exits in almost every
  window, at every λ. LeWM's single prediction is almost never on an exit (0–2%).
- **Probes:** all encoders localise the agent essentially perfectly, landings included. At this data scale, LeWM's
  failure to branch is the deterministic predictor, not the representation.
- **λ:** the score saturates (differences of about 1e-5), so the fixed rule picks **LeWM 0.13, seq-flow 0.02** by
  noise-level margins.
  - seq-flow 0.02 also has the best masked energy score and ties for the best valid fraction.
  - LeWM's landing error falls monotonically with λ, so 0.13 is defensible.
  - **To confirm with the user before final teleport training.**
- Figures: `paper/figs/v2/teleport/{train_curves,lambda_probes,lambda_branching}.{pdf,png}` (legends moved outside the
  panels by job `little-garden`).
  Tables and data: `v2/paper_data/teleport/{screen_table.csv,screen_table.md,train_curves.csv}`; per-model JSON:
  `v2/probes/teleport/`.
- Disk: repo at 60 GB of the 100 GB cap.

## Notes
- One rule slip by the agent: a single `py_compile` syntax check (under a second) on the login node; no other local compute.
- Jobs: `alabasta` (render), `zou` (screen), `dressrosa` (probes + figures, 4 min), `fishman-island` (figure tick fix,
  10 s), `little-garden` (legend fix, 10 s).

## Final training (job `gear-fifth`, one H100, started 2026-12-06 13:45 IST)
- Earlier attempts, cancelled early and deleted: `enies-lobby` (A6000, ~6k steps; moved to an H100 at the user's request)
  and `egghead` (H100, ~8k steps; LeWM was data-loader-bound at 11.3 it/s with 16 workers while seq-flow ran at 20-22
  it/s, so LeWM would have trained alone for ~1.3 h below the H100's 75% utilisation floor).
- Speeds on the H100 (gear-fifth): seq-flow 22 it/s, DF seq-flow 21 it/s, LeWM 11.7 it/s; GPU util 86–90%, memory ~78%
  (VRAM holder). LeWM's speed is the same with 16 or 32 loader workers and only ~5% higher while the GPU is otherwise
  free, so it is limited by its own main process (Lightning step overhead), not by data loading or the GPU. It will
  train alone for ~1.5 h after seq-flow and DF finish (~15:30 IST); one utilisation sample taken while it ran almost
  alone read 50%. LeWM saves a full Lightning checkpoint (`last.ckpt`, with optimizer state) every epoch, so an
  eviction would cost at most one epoch.
- λ confirmed by the user: **LeWM 0.13, seq-flow 0.02**. DF seq-flow (history noising, τ ~ U(0.9, 1)) is trained next to
  seq-flow at the same λ, as on Push-T.
- One H100 (nodex1, 64 CPU, 192 Gi, shm 48 Gi): `TF_lewm_lam0.13`, `TF_seqflow_lam0.02`, `TF_dfseqflow_lam0.02` side by
  side under MPS, 10 epochs each (133,030 steps). Script: `experiments/v2/teleport/final.sh` with `LEWM_WORKERS=32
  SF_WORKERS=8 VRAM_HOLD=1`. The user moved it from the A6000 (ETA ~20:30) to an H100 for speed and approved holding idle
  VRAM with empty tensors (`v2/tools/vram_hold.py`, ~80% of the GPU's memory, never touched) to stay above the H100's
  75% VRAM floor. Train and val files are staged in RAM; worker counts do not change the data order.
- Differences from the screen: 10 epochs; more loader workers (LeWM 32 instead of 1, seq-flow 8; no effect on the data order); seq-flow
  evaluates in training every 2 epochs and keeps weights-only snapshots every 2 epochs (`--snap_every 26606`, new flag).
- Same job afterwards: probes + branching every 2 epochs for all three models → `v2/probes/teleport_final/`; figures
  `paper/figs/v2/teleport/final_{train_curves,over_training,summary}`; tables
  `v2/paper_data/teleport/final_{table,over_training,train_curves}` (`fmjepa/teleport_final_figs.py`).

### What happened to gear-fifth, and the resume (job `impel-down`)
- seq-flow and DF seq-flow finished all 10 epochs at 15:25 IST (1 h 40 min). Final in-training linear probes:
  position R² 0.94 (seq-flow) and 0.90 (DF); after a 5-step rollout 0.88 and 0.84. Checkpoints, plus snapshots every
  2 epochs, are in `home/.stable_worldmodel/fmjepa_ckpt/TF_{seqflow,dfseqflow}_lam0.02{,_step*}.pt`.
- LeWM then trained alone at ~12.5 it/s. It is bound by its main process, so it used only 35–55% of the GPU, under the
  H100's 75% floor. Falcon raised an eviction risk at 15:26. The job was cancelled at 16:30, just before the
  eviction, 7.2k steps into epoch 9. Epochs 1–8 are saved (`weights_epoch_1..8.pt` and the full Lightning
  `last.ckpt`).
- The resume runs in one H100 job together with the Push-T λ = 0.11 runs (`experiments/v2/marineford.sh`).
  The two Push-T runs keep the GPU busy after LeWM finishes, so the job stays above the floor.
  - `last.ckpt` is copied to `checkpoints/TF_lewm_lam0.13/TF_lewm_lam0.13_weights.ckpt`, where LeWM's `train.py`
    looks for a checkpoint to resume from.
  - LeWM's `train.py` resumes with `trainer.max_epochs=10` unchanged. The weights, optimizer, scheduler and loop
    state are all restored: the log reads "Restored all states".
  - Restoring the full state needs `LEWM_CKPT_WEIGHTS_ONLY=0`. This is a one-line change to LeWM's `train.py`, in
    `lewm_resume.patch`, and it does not change training.
  - Epoch 9 sees a different data order than an uninterrupted run would. Lightning does not save the random
    sampler's state, so this cannot be avoided.
  - The loss curve joins gear-fifth's `metrics.csv` (epochs 1–8; the cancelled epoch 9 rows are dropped) with the
    resumed run's (epochs 9–10).
- The first attempt of that job (`marineford`) was cancelled after 4 minutes. The VRAM holder took 61 GiB before
  the runs had allocated their memory, and the Push-T DF run hit CUDA OOM while compiling. In the relaunch
  (`impel-down`) the holder starts only after both Push-T runs pass step 1000.

## Final teleport results (job `impel-down`, done 2026-12-06 17:54 IST)
- LeWM resume worked: epochs 9–10 ran 16:42–17:50 IST. The merged loss curve has no step at the join. Val loss by
  epoch: 0.241, 0.212, 0.200, 0.193, 0.189, 0.185, 0.183, 0.182 | resume | 0.1805, 0.1812. The learning rate also
  carries on smoothly (4.877e-6 → 4.859e-6 at step 106,423 → 106,449).
  - `metrics.csv` keeps the per-epoch validation rows for all 10 epochs. Per-batch validation rows (`validate/*_step`,
    no epoch column) come from the resumed run only.
- Probes and branching for 15 checkpoints: LeWM at epochs 2, 4, 6, 8, 10, and seq-flow and DF at the same epochs
  (snapshots `_step26606…106424` + final). Same protocol as the screen (RBF probe; 256 VAL jump windows; 16 samples).

| arm (epoch 10) | λ | R² land | err land | valid (masked) | exits/window | windows ≥2 exits | ES/copy (masked) | valid (unmasked) | windows ≥2 exits (unmasked) |
|---|---|---|---|---|---|---|---|---|---|
| LeWM | 0.13 | 1.000 | 0.02 | 0.000 | 0.00 | 0.00 | 3.44 | 0.105 | 0.00 |
| seq-flow | 0.02 | 1.000 | 0.15 | 0.737 | 1.15 | 0.15 | 2.88 | 0.314 | 0.04 |
| DF seq-flow | 0.02 | 1.000 | 0.13 | 0.825 | 1.37 | 0.31 | 3.19 | 0.340 | 0.27 |

- **seq-flow still beats LeWM on the jump:** LeWM's single prediction never lands on an exit when post-jump actions
  are masked. With the actions left in, it lands on one in ≤ 10% of windows. Both flow arms put 74–83% of samples on
  a real exit, with a lower energy score.
- **But branching collapses with longer training.** At epoch 2 (as in the screen) seq-flow covers 2.9 of 3 exits per
  window. ≥ 2 exits are hit in 99% of windows, and with actions left in its exit shares are 0.31 / 0.35 / 0.34
  (true 80 / 84 / 92 of 256). From epoch 4 on, both flow arms put 85–99% of their on-exit samples on the sealed
  (1,7) exit. At epoch 10, ≥ 2 exits are hit in 15% of windows (seq-flow) and 31% (DF) masked, and 4% / 27% unmasked.
  - DF keeps clearly more diversity than plain seq-flow at every epoch after 2.
  - LeWM's rare valid predictions also land mostly on (1,7) (0.67 of them at epoch 10). (1,7) is the exit nearest the
    mean of the three exits, so the flow arms may be drifting toward a mean-like mode. Not tested.
  - The cause is not established. Candidates: (a) over-fitting the 2,743 training teleports (each one appears in
    several overlapping windows every epoch, for 10 epochs); (b) mode collapse of the flow head under the weak SIGReg (λ =
    0.02). A cheap test (no training): run the same branching eval on TRAIN jump windows. Collapse there too means (b);
    correct branching on TRAIN but not VAL means (a). **Needs a job, so it is for the user to approve.**
  - For the paper the epoch-2 checkpoints show the intended behaviour. Reporting them needs a rule fixed before
    looking (e.g. early stopping on a VAL branching metric). This is the user's call.
- ES/copy is the energy score of the probe-decoded positions against the true landing, divided by the copy baseline
  (distance from the last observed position to the landing); lower is better. It rises with training for all three
  arms; for the flow arms this goes with the collapse onto (1,7).
- Figures `paper/figs/v2/teleport/final_{train_curves,over_training,summary}.{pdf,png}` were checked by eye. In
  `final_summary` the grid lines are drawn over the bars. The script is fixed (`axes.axisbelow`), but the figure needs a
  re-render in the next job that runs figures.
- Tables: `v2/paper_data/teleport/final_{table,over_training,train_curves}.*`.

## Diagnostic: the collapse is not over-fitting (job `baratie`, start of job, 2026-12-06 ~20:50 IST)
- Same branching evaluation on 1,024 TRAIN jump windows in LeWM's training split, i.e. windows the models trained on
  (`probe_eval_teleport.py` with `WINDOWS=train`; true exit shares 0.32 / 0.34 / 0.34 vs VAL 0.31 / 0.33 / 0.36).
- TRAIN and VAL agree to within ~0.02 for every checkpoint. seq-flow λ 0.02, epoch 2 → 10 (masked, TRAIN):
  ≥ 2 exits hit 0.99 → 0.14, share on (1,7) 0.54 → 0.99. DF: 0.92 → 0.32, 0.73 → 0.96. So the flow models lose the
  other exits on the very windows they trained on. This is the loss of modes the v1 paper calls R3 (too-weak SIGReg),
  appearing with longer training, not over-fitting.
- The user then asked for a higher teleport λ: **0.16** (v1's 0.037 × 4.4, the factor Push-T moved by). seq-flow and DF
  at 0.16 are training in `baratie` (one A6000, 10 epochs, the same flags, `experiments/v2/teleport/final_lam016.sh`).
  LeWM stays at 0.13.
- Figure `paper/figs/v2/teleport/final_trainwin.{pdf,png}` and table `v2/paper_data/teleport/final_trainwin.{csv,md}`.
  The λ 0.02 figures were re-rendered as `final_lam0.02_*` (summary bars with the grid fix). The unsuffixed `final_*`
  files are the impel-down originals.

## λ 0.16 finals (job `baratie`, done 2026-12-07 00:31 IST)
VAL jump windows, post-jump actions masked, K = 16, 16 samples per window (`v2/probes/teleport_final/`):

| epoch | seq-flow valid / ≥2 exits / ES/copy / share (1,7) | DF valid / ≥2 exits / ES/copy / share (1,7) |
|---|---|---|
| 2 | 0.87 / 0.86 / 2.75 / 0.78 | 0.67 / 0.89 / 1.45 / 0.37 |
| 6 | 0.88 / 0.99 / 1.68 / 0.45 | 0.95 / 0.91 / 2.66 / 0.72 |
| 10 | 0.95 / 0.87 / 2.70 / 0.73 | 0.96 / 0.87 / 3.03 / 0.76 |

(λ 0.02 at epoch 10: seq-flow 0.74 / 0.15 / 2.88 / 0.98; DF 0.82 / 0.31 / 3.19 / 0.96. LeWM λ 0.13: valid 0.00, ES/copy 3.44.)
- Branching holds to epoch 10 at λ 0.16 (≥ 2 exits in 87% of windows vs 15% / 31% at 0.02), and more samples land on an exit.
- But the exit shares stay wrong: 73–76% of on-exit samples go to (1,7) (truth 31%), and ES/copy rises again as that
  share grows (seq-flow after epoch 6, DF after epoch 2). TRAIN windows give the same numbers (within ~0.03), so this is not over-fitting either.
- Figures `final_lam0.16_*`, `final_lambdas_over_training`, `final_trainwin` (checked by eye; the x ticks of
  `final_lambdas_over_training` read 2.5/5/7.5, fixed in the script, re-render with the next job).

## What the training dynamics do (job `drum-island`, analysis only, done 2026-12-07 00:32 IST)
`fmjepa/teleport_dynamics.py` on 25 checkpoints (seq-flow and DF at λ 0.02 and 0.16, epochs 2–10; LeWM λ 0.13,
epochs 2–10), on the 2,215 TRAIN jump windows of the training split (1,024 for sampling). Measured per checkpoint:
where the encoder puts each exit's landing frames (the predicted frame, 2 rows after the jump) and ordinary frames at
the same places; the predictor's x-prediction from pure noise, written as weights on the three exit centroids (its
implied outcome probabilities); sampling with K = 4/16/64 and the step at which each sample's exit is settled; the same
sampler with the **exact** denoiser for the empirical landing distribution, on the model's own latents; and the flow
loss's pull on the landing latents (the direction x̂ − z the loss moves z) per noise level, next to the exact
denoiser's (the irreducible part). Tables `v2/paper_data/teleport/dynamics_{summary,ksteps}.{csv,md}`,
`dynamics_by_s.csv`; figures `paper/figs/v2/teleport/dynamics_{geometry,belief,pull,commit}` (titles overlap in three
of them: fixed in the script, re-render with the next job).

**Two separate failures, plus a measurement effect.**
1. **The encoder merges the landing frames of (6,1) and (6,10)** (weak SIGReg). Distance between the two exits'
   landing-frame centroids, epochs 2 → 4 → 6 → 8 → 10:
   - seq-flow λ 0.02: 9.0 → 3.2 → 1.7 → 1.4 → 1.3 (ordinary frames at the same two places: 9.5 → 5.1 → 4.5 → 4.9 → 4.9)
   - DF λ 0.02: 5.9 → 2.8 → 2.4 → 1.9 → 1.8 (ordinary 7.0 → 6.7)
   - seq-flow λ 0.16: 15.4 → 14.2 → 13.6 → 13.5 → 13.6 (ordinary 15.7 → 15.1): no merge
   - LeWM λ 0.13 (MSE): 5.5 → 4.3 → 4.0 → 3.6 → 3.2 while ordinary frames there move APART (11.0 → 14.1)
   Landing frames end 3–4 units (flow λ 0.02) or 6–9 units (LeWM) closer to the other exit than ordinary frames at the
   same place, so the force acts on the frames that follow a jump. Exit separation ÷ within-exit spread falls
   8.0 → 1.5 (seq-flow λ 0.02); the effective rank of all latents is 36 → 53 at λ 0.02 vs 88 → 119 at λ 0.16.
2. **The predictor is biased toward (1,7), at every λ, in LeWM too, from epoch 2.** Weight on (1,7) of the
   prediction from pure noise (truth 0.32): seq-flow λ 0.02 0.61 → 0.78, λ 0.16 0.75 → 0.73 (0.54 at epoch 6), DF
   λ 0.02 0.65 → 0.85, λ 0.16 0.53 → 0.76; LeWM's single prediction 0.59 → 0.86. 74–81% of samples have their exit
   settled at the very first sampling step, so this bias sets the exit shares. The flow loss above the exact denoiser
   sits at high noise (s < 0.3) and does not shrink with training (at λ 0.02 it grows: 0.14 → 0.20 at s = 0). λ 0.16 does not fix this: share of on-exit
   samples on (1,7) 0.73 at epoch 10.
3. **Measurement effect at λ 0.02:** in latent space ~27% of epoch-10 seq-flow samples are nearest the (6,1)/(6,10)
   centroids (nearest-centroid shares 0.72 / 0.24 / 0.03), but the merged region decodes to positions between those
   two exits (36 units apart), i.e. "invalid"; so "99% of valid samples on (1,7)" = bias (2) + the merge (1).
- **The pull** toward the other exits is concentrated at s < 0.3 and equals the exact denoiser's there (the
  irreducible part: the jump's uncertainty itself). Relative to the exit distances it is about the same at λ 0.02 and
  0.16; what differs is how much the encoder yields. LeWM's MSE is the s = 0 case at every step (pull ~3.8 vs
  ~0.8–1.5 for the flow at its training noise levels), and it merges the exits even at λ 0.13.
- **Ruled out:** sampling steps (K 4 / 16 / 64 give the same shares, e.g. λ 0.16 epoch 10 ≥2 exits 0.88 / 0.89 /
  0.90); geometry making branching impossible (the exact denoiser on the same latents reaches ≥ 2 exits in 100% of
  windows with (1,7) share 0.30–0.33 at every checkpoint; caveat: it lands exactly on stored training latents, which a
  learned head cannot do when two exits are 1.3 apart); over-fitting (TRAIN = VAL).
- **Why (1,7), not tested:** (1,7) is a sealed room holding 18% of all training frames (362,639 rows within 3 units vs
  39,309 and 42,782 for the other exits); its landing latents sit at the centre of the latent distribution (centroid
  1.1–3.1 from the global mean vs 8–12 for the others) and are spread wide (RMS 6–13 vs 0.5–5.5). A predictor that
  under-fits a rare event (jumps are 0.14% of transitions) and shrinks toward the centre of the latents lands on (1,7).

## The (1,7) bias is an artefact of the masked evaluation (job `jaya`, done 2026-12-07 01:25 IST)
`fmjepa/teleport_bias.py`, TRAIN jump windows (1,024), K = 16, the same noise in every setting; the last action block
(5 actions) spans the jump, and its last 2 actions come after landing. Tables `v2/paper_data/teleport/bias_actions.{csv,md}`,
figure `paper/figs/v2/teleport/bias_actions` (x labels overlap: fixed in the script, re-render with the next job).
- **The data is not biased toward an exit at the jump.** Jumps in the TRAIN file land on (1,7) / (6,1) / (6,10)
  937 / 901 / 905 times; training windows whose predicted step crosses a jump: 3,720 / 3,552 / 3,626. The two teleport
  entrances, (0,16) and (20,12), lead to the exits evenly (χ² 1.7, 2 dof). **What differs is what follows:** (1,7)
  is sealed (0% of its landings are followed by another jump vs 93% / 20%), so 18% of all frames and 9–10× more
  training targets lie near it (319,910 vs 31,548 / 34,474 windows); and the actions right after landing differ: at
  (6,1) / (6,10) the agent heads in −y (mean normalised action ≈ −0.85 / −1.07), at (1,7) the mean is ≈ 0. Near-zero
  actions are not more common at (1,7) than elsewhere (17.7% of rows with |a| < 0.25 vs a base rate of 18.1%).
- **So a zero post-jump action is evidence for (1,7)**, and the models have learned that post-landing actions carry
  this information. Share of on-exit samples on (1,7) (truth 0.32):

  | model | post-jump actions = 0 (as evaluated so far) | from other jumps (correct "unknown") | true actions |
  |---|---|---|---|
  | seq-flow λ 0.02 ep 2 | 0.54 | 0.34 | 0.32 |
  | seq-flow λ 0.02 ep 10 | 0.99 | 0.98 (valid 0.33) | 0.99 |
  | seq-flow λ 0.16 ep 10 | 0.73 | **0.34** (0.34 / 0.31 / 0.34, valid 0.98, ≥2 exits 1.00) | 0.32 |
  | DF λ 0.16 ep 10 | 0.75 | **0.34** (0.34 / 0.30 / 0.36, valid 0.98, ≥2 exits 1.00) | 0.32 |
  | DF λ 0.02 ep 10 | 0.96 | 0.83 (valid 0.36) | 0.85 |

  LeWM's prediction (a single point, mostly between exits) has weight 0.86 on (1,7) with zeros and 0.32 with actions
  from other jumps. With the true actions the λ 0.16 models separate (1,7) from the (6,x) side (true (1,7): 0.69 on
  (1,7); true (6,1) or (6,10): ~0.15 on (1,7), the rest split evenly between (6,1) and (6,10), whose post-landing
  actions look alike) -- the right posterior given what the actions reveal.
- **Consequences.** (a) At λ 0.16 the models predict the true exit distribution; the "bias" in all branching numbers
  so far (screen and finals) comes from conditioning on zeros. Branching should be evaluated with post-jump actions
  drawn from other jumps (marginalised), on VAL windows -- a re-evaluation (no training) is needed for the paper's
  numbers. (b) At λ 0.02 the encoder merge (above) remains a real failure: with the correct actions only 33–36% of
  samples land on an exit. (c) For planning / the actor-critic: within a 5-step action block the model reads the
  outcome from actions taken after the jump, so a planner could "choose" the exit through those actions (they are
  chosen after landing in the data, not causes of it). This needs a fix before teleport planning.

## Corrected teleport results: post-jump actions marginalised (job `whole-cake`, done 2026-12-07 01:48 IST)
`fmjepa/probe_eval_teleport.py` now reports `marginal` (primary): the 2 post-jump actions of the conditioning block
are taken from another VAL jump window, a different donor for each of the 16 samples (LeWM: 16 predictions, one per
donor). `masked` (zeros) and `unmasked` (true) are recomputed with the same seeds and match the earlier numbers exactly.
All figures/tables (`final_lam*_*`, `final_lambdas_over_training`, `final_trainwin`) now plot `marginal`; the csv/md
tables keep the masked columns. VAL jump windows (256), K = 16:

| epoch 10 | valid | windows ≥ 2 exits | ES/copy | share (1,7) / (6,1) / (6,10) of valid |
|---|---|---|---|---|
| LeWM λ 0.13 | 0.08 | 0.02 | 2.29 | 0.91 / 0.07 / 0.02 (few valid) |
| seq-flow λ 0.16 | 0.98 | 1.00 | 1.66 | 0.35 / 0.31 / 0.34 |
| DF seq-flow λ 0.16 | 0.98 | 1.00 | 1.80 | 0.35 / 0.30 / 0.35 |
| seq-flow λ 0.02 | 0.33 | 0.10 | 2.02 | 0.98 / 0.02 / 0.00 |
| DF seq-flow λ 0.02 | 0.35 | 0.47 | 2.07 | 0.83 / 0.05 / 0.12 |

(truth on VAL: 0.31 / 0.33 / 0.36.) Over training at λ 0.16: ≥ 2 exits 0.99–1.00 at every epoch for seq-flow, 0.93–1.00
for DF; valid rises to 0.98; ES/copy is lowest at epoch 6 (seq-flow 1.22) and epoch 2 (DF 1.18), and ends at 1.66 / 1.80
(LeWM 1.85 → 2.29). TRAIN windows give the same numbers (`final_trainwin`). λ 0.02 still collapses (encoder merge).
- Caveat: borrowed post-jump actions carry their donors' landing information, so the right exit shares come partly
  from the model reading those actions (with true actions the λ 0.16 models separate (1,7) from (6,x) but split (6,1)
  vs (6,10) by sampling). The clean fix, needed anyway before planning / the actor-critic (a policy in imagination
  could "choose" the exit through post-jump actions; cf. Rezende et al. 2020, causally correct partial models), is to
  train with post-jump actions resampled from other jumps (option A) and add a spurious-control check. Not run.
- Data check (whole-cake, bias table step): neither dataset repeats actions within the 5-step blocks: 0.0% of
  consecutive Push-T actions and 0.05% of teleport actions are identical (longest run 4 steps); stacked per-step
  actions are what both datasets give the model, and what the planner executes (5 distinct actions per block).

## Decision-rate data: results (jobs `elbaf` + `brook`, done 2026-12-07 07:30 IST)
Data `pointmaze_teleport_ar5_{train,val}` (job `amazon-lily`): OGBench's pointmaze-teleport expert, each action held
5 env steps, one stored row per decision; training at frameskip 1 over rows (action input 10 = the held action × 2).
A block's action is chosen before the jump, so nothing in the conditioning follows the landing: the branching
evaluation uses the true actions (`unmasked`, the only protocol for this set). λ: LeWM 0.13, seq-flow / DF 0.16.
- Training: `elbaf` (one H100, the three runs packed, flow runs capped at 50% of the SMs under MPS) finished seq-flow
  and DF at 04:53 (10 epochs, 136,400 steps, 4 snapshots each). LeWM alone then fell to ~38% util and Falcon flagged
  eviction risk, so `elbaf` was cancelled at 04:55 with LeWM 5 epochs done (its partial epoch 6, ~6,450 steps, lost).
  `brook` (one A6000, 8 it/s) resumed LeWM from the epoch-5 Lightning checkpoint ("Restored all states") for epochs
  6–10 (148 min), then ran the probes and figures.
- LeWM's loss curve: brook's script picked elbaf's metrics.csv (elbaf's pod flushed it after brook's start marker),
  so the two files were merged by hand afterwards (`v2/runs/teleport/TA5_lewm_lam0.13/csv_logs/version_0/`, sources in
  `SOURCE_stable_pretraining_run_dirs.txt`). `ar5_lam0.16_train_curves.{png,pdf,csv}` were rendered before the merge
  and still stop LeWM at epoch 5.5: re-render in the next job.

VAL jump windows 1,222 (true exits (1,7) / (6,1) / (6,10) = 0.35 / 0.33 / 0.33), K = 16, epoch 10:

| | valid | exits / window | windows ≥ 2 exits | ES / mean copy | exit-share TV | share (1,7) / (6,1) / (6,10) |
|---|---|---|---|---|---|---|
| LeWM λ 0.13 | 0.00 | 0.00 | 0.00 | 0.836 | – | no valid prediction |
| seq-flow λ 0.16 | 0.96 | 2.97 | 1.00 | 0.492 | 0.024 | 0.37 / 0.30 / 0.33 |
| DF seq-flow λ 0.16 | 0.96 | 2.98 | 1.00 | 0.493 | 0.030 | 0.38 / 0.31 / 0.32 |

- Over training (every 2 epochs): seq-flow valid 0.82 → 0.83 → 0.93 → 0.95 → 0.96, ≥ 2 exits 0.99–1.00 throughout,
  ES / mean copy 0.552 → 0.544 → 0.513 → 0.495 → 0.492, TV 0.09–0.13 at epochs 2–6, 0.02–0.03 at
  8–10. DF tracks it (valid 0.82 → 0.96, ES / mean copy 0.537 → 0.555 → 0.518 → 0.491 → 0.493, TV 0.03–0.09). LeWM: valid 0.00 at every epoch, ES / mean copy
  0.864 → 0.836: with nothing after the jump in its input, its single prediction lands between the exits (> 2 units
  from all three) instead of on one. No collapse onto (1,7) for any model, and no drift late in training.
- Encoder probes: R² 1.000 for all; landing-frame position error 0.02 (flows) vs 0.26 (LeWM, rises from 0.06 at
  epoch 2).
- Figures `paper/figs/v2/teleport/ar5_lam0.16_{summary,over_training,train_curves}`, `ar5_lambdas_over_training`;
  tables `v2/paper_data/teleport/ar5_*`; probe JSONs `v2/probes/teleport_final_ar5/`. Train-window evaluation not run.

Original data, re-scored with the proper metric (elbaf, during training; `marginal`, epoch 10, VAL 256 windows):

| | ES / mean copy | TV | ES/copy (per window, improper) |
|---|---|---|---|
| LeWM λ 0.13 | 0.690 | 0.598 | 2.302 |
| seq-flow λ 0.16 | 0.514 | 0.034 | 1.634 |
| DF seq-flow λ 0.16 | 0.514 | 0.036 | 1.756 |
| seq-flow λ 0.02 | 0.667 | 0.666 | 2.011 |
| DF seq-flow λ 0.02 | 0.596 | 0.516 | 2.036 |

The per-window ES/copy differs from whole-cake's by ≤ 0.05 (1.66 → 1.63, 1.80 → 1.76, 2.29 → 2.30) with the same
seeds: whole-cake ran on an A6000, elbaf on an H100 (sampling numerics); not looked into further.
`final_*` figures re-rendered with ES / mean copy (brook).

## Actor-critic in imagination, K choice, drift / artifacts (jobs chopper → foosha, cocoyasi, orange-town, shells-town, ohara; 2026-12-07)

Design: `fmjepa/teleport_ac.py` (docstring). One goal-conditioned actor-critic (REINFORCE + λ-return critic, batch 1024 x
15 imagined decisions from TRAIN states, reward = reaching within 1 unit of the goal by each model's own position probe)
inside each frozen decision-rate world model (epoch 10), 15,000 updates, single seed. Real-maze checks on OGBench's 5
teleport tasks (40 episodes per task at 3,750 / 7,500 / 11,250; final 100 per task, shared seeds).
Jobs: chopper (30 CPU, cancelled: over-sized) → franky (cancelled to add torch.compile) → foosha (K=2 arms; cancelled
during the flows' final checks after eviction warnings: CPU-bound checks left the GPU idle) → cocoyasi (K=4 flows,
staggered, no final checks) → final checks on CPU in float32 (`fmjepa/teleport_ac_final.py`): orange-town (K=2),
shells-town (K=4). LeWM's A6000 bf16 final (0.154) vs CPU fp32 (0.160): the device / precision does not matter.

**K selection** (rule fixed before results: smallest K within 2% of the best on jump ES/mean copy and on 15-step rollout
ES): K = 2 for seq-flow and DF (DF passes by 0.001; K >= 4 lands 96% of jumps on exits vs 80% at K = 2). Rollout ES at 15
steps grows with K for both (K=32: ~1.0), DF lower than seq-flow at every K. Table / figure `ac_ksel`.

**Real success** (`v2/paper_data/teleport/ac_final.md`, `ac_over_training.md`; figures `ac_success`, `ac_tasks`,
`ac_imagined_vs_real`, `ac_train_curves`):

| policy | 3,750 | 7,500 | 11,250 | final 15,000 (95% CI) | mean of 4 | teleport | trapped | imagined |
|---|---|---|---|---|---|---|---|---|
| LeWM | 0.075 | 0.195 | 0.165 | 0.160 (0.13-0.20) | 0.149 | 0.40 | 0.17 | 0.98 |
| seq-flow K=2 | 0.295 | 0.220 | 0.285 | 0.212 (0.18-0.25) | 0.253 | 0.50 | 0.24 | 0.96 |
| DF K=2 | 0.075 | 0.175 | 0.390 | 0.406 (0.36-0.45) | 0.262 | 0.50 | 0.23 | 1.00 |
| seq-flow K=4 | 0.150 | 0.315 | 0.060 | 0.122 (0.10-0.15) | 0.162 | 0.30 | 0.18 | 0.85 |
| DF K=4 | 0.330 | 0.095 | 0.125 | 0.148 (0.12-0.18) | 0.175 | 0.40 | 0.19 | 0.99 |
| oracle avoiding teleporters | | | | 0.990 | | 0.00 | 0.00 | |
| oracle taking teleporters | | | | 0.582 | | 0.80 | 0.41 | |

- Per task the deterministic test policy is all-or-nothing (all 40 episodes end the same way); which tasks a policy solves
  flips between checkpoints, so single checkpoints are snapshots. DF K=2's final lead is task 2 (0.98 vs 0 for the
  others), which DF failed at 3,750 / 7,500. Task 1 success is the exit draw (every policy teleports; shared seeds).
- No policy learns teleporter avoidance (30-50% of episodes enter one; LeWM 40%). Imagined success 85-100% vs real
  12-41%: the policies exploit model errors. Real failures end pressed against a wall between the agent and the goal;
  imagined runs contain leaps > 2 units per decision away from any exit, and flow-model imagined runs that land in the
  sealed (1,7) room still reach the goal (walk out through walls). The data (expert navigation) has no wall contacts.
- K = 4 is no better than K = 2 (both flows ~ LeWM at K = 4); the advantage over LeWM in the actor-critic is fragile.
- Not pursued (the user, 2026-12-07: future work): pessimism against off-data imagined states (MOReL-style halt / MOPO-
  style penalty with the latent nearest-neighbour distance as detector, which separates recorded actions (1.5-2x) from
  wall pushes (8-18x) without penalising the teleporter's real randomness); behaviour cloning rejected (the data expert
  takes teleporters); planning (would exploit the same errors).

**Drift / artifacts** (job ohara, `fmjepa/teleport_drift.py`; `v2/paper_data/teleport/drift_summary.md`, figures
`drift_true`, `drift_artifacts`, `drift_offdata`, `drift_wallpush`; simulator replay of recorded actions exact):
- Recorded actions, no teleport, 100 decisions: ES LeWM 0.34, seq-flow 0.22 / 0.42 (K=2/4), DF 0.17 / 0.15; spurious
  leaps LeWM 5.8%, seq-flow 0.7 / 1.7%, DF 0 / 0%; latent distance to data x1.45 / x1.99 / x1.72.
- Off-data actions (true positions from OGBench's simulator): DF has the lowest error for random (1.2 vs 1.8-2.1),
  persistent random (10.1-10.3 vs 11.2-12.2) and wall-push actions (7.2-7.4 vs 9.4-10.0); fewer in-wall positions and
  leaps than seq-flow, closer to the data than seq-flow (LeWM's latents stay closest).
- Every model walks through walls (wall push: true displacement 1.5, predicted 4.8-5.6; DF furthest). DF's states stay
  plausible (open cells, near the data) rather than respecting walls.
- Reading: diffusion forcing (noisy-context training) reduces drift and artifacts relative to seq-flow, the user's
  hypothesis; it does not teach walls (absent from the data).

**Imagination GIFs** (README top, the user's request): `paper/figs/v2/teleport/imagination_k4_{lewm,seqflow_k4,
dfseqflow_k4}.gif` (+ stills, `imagination_k4.{pdf,png}`): K = 4, one VAL window with a teleport (rule: one jump at
decisions 5-15 to a non-trap exit, most movement after it; fixed before the run), same 3 history frames and 100 recorded
actions for all three.

## Route choice in imagination (job `syrup-village`, done 2026-12-07 22:15 IST)

Design: `fmjepa/teleport_route.py` (docstring; rule fixed before results). No training: OGBench's oracle expert is run
inside each frozen decision-rate world model (epoch 10), steering from the position the model's own probe decodes, along
two routes: the **teleport route** (`expert_naive`, walks into teleporters when shorter) and the **detour**
(`expert_avoid`, teleporter cells walled off). The oracle follows the maze map and never pushes into walls, so the
models' wall errors cannot be exploited. Same 500 starts as the experts' real episodes (start / goal check: exact; batched
oracle vs `oracle_action`: 2e-16). Truth = those real episodes (`experts.json`). Tasks 1, 3, 4, 5: the teleport route
succeeds 46-49% (trapped ~51%: landing at (6,1) leads back into the (5,1) teleporter, so the risk compounds), the detour
95-100% but 51-96 decisions; task 2: no teleporter on either route (control). LeWM: 1 rollout per start; LeWM + Gaussian
noise (sigma = per-dim std of LeWM's one-step VAL residuals, 4,096 windows): 16; flows K = 2 and 4: 16.

| model | value error | teleport route success (pred / true 0.48) | trapped (pred / true 0.51) | choice accuracy (95% CI) | mean regret (95% CI) |
|---|---|---|---|---|---|
| LeWM | 0.134 | 0.60 | 0.00 | 0.952 (0.78-0.97) | 0.016 (0.007-0.092) |
| LeWM + Gaussian noise | 0.120 | 0.78 | 0.10 | 0.966 (0.86-0.98) | 0.013 (0.007-0.057) |
| seq-flow K=2 | 0.022 | 0.44 | 0.53 | 0.986 (0.986-0.993) | 0.002 (0.001-0.002) |
| seq-flow K=4 | 0.025 | 0.43 | 0.55 | 0.979 | 0.003 |
| DF seq-flow K=2 | 0.028 | 0.42 | 0.56 | 0.986 | 0.002 |
| DF seq-flow K=4 | 0.022 | 0.43 | 0.56 | 0.986 | 0.002 |
| always detour / always teleport route | | | | 0.683 / 0.317 | 0.119 / 0.322 |

Value error = mean |predicted - true success| over 5 tasks x 2 routes x 40 budgets (5-200 decisions); success / trapped at
200 decisions, mean over tasks 1, 3, 4, 5; accuracy over the 145 of 160 (task, budget) pairs whose routes differ by > 0.1.
Tables `v2/paper_data/teleport/route_{choice,tasks,curves}`, figures `paper/figs/v2/teleport/route_{curves,choice}`.
- The flow models predict the gamble: success-by-budget curves within ~0.05 of the truth on every task, including the
  steps of chained teleports (tasks 1, 5), and the trap risk (0.53-0.56 vs 0.51). Their first imagined jumps land on an
  exit 73-83% of the time ((1,7) over-represented, (6,1) rare on task 4), the rest > 2 units from any exit.
- LeWM predicts no risk at all (trapped 0.00): every first jump lands between the exits (100% "none"), and what follows
  depends on the task: the shortcut "always works" on tasks 3 / 4 (0.99 / 0.98 vs 0.49 / 0.46) and "never" on task 1
  (0.00 vs 0.47). Unimodal noise does not help (value error 0.120, trapped 0.10). LeWM also imagines jumps on the detour
  (25% of runs; real 0%).
- The decision test is weak: every model picks well (0.95-0.99), because the detour succeeds ~100% whenever the budget
  allows it, so LeWM's 0.98-0.99 for the shortcut still falls just below it. The regret gap (0.016 vs 0.002) is small.
  The clear result is the value prediction (5-6x lower error), not the choice.
- `route_choice` re-drawn by job `mock-town` (legend moved, prediction-error panel added; value-error 95% intervals:
  LeWM 0.130-0.139, flows 0.019-0.032).

**Post hoc** (job `mock-town`, CPU, from `route.json`; the score was chosen after the results above, with the user's
go-ahead): choose the route with the higher expected discounted success E[gamma^T 1(goal)], as an RL return values it.

| gamma | true best (tasks 1/3/4/5) | LeWM regret (picks) | LeWM + noise | flows (all four) | always detour / teleport |
|---|---|---|---|---|---|
| 0.95 | T/T/T/T | 0.000 (D/T/T/T) | 0.000 | 0.000 | 0.182 / 0.000 |
| 0.98 | D/T/T/T | 0.000 | 0.000 | 0.000-0.019 | 0.115 / 0.022 |
| 0.99 | D/D/T/T | 0.029 | 0.029 | 0.002 | 0.002 / 0.087 |
| **0.995** (actor-critic's) | D/D/D/D | **0.117** (D/T/T/D) | 0.117 | **0.000** | 0.000 / 0.252 |
| 0.999 | D/D/D/D | 0.219 (D/T/T/D) | 0.219 | 0.000 | 0.000 / 0.450 |
| 1 | D/D/D/D | 0.000 | 0.000 | 0.000 | 0.000 / 0.510 |

- With a moderate time preference (gamma 0.99-0.999, i.e. the actor-critic's 0.995) LeWM takes the shortcut on tasks 3
  and 4, where it believes the gamble is safe, and loses 0.20-0.46 discounted success there; the flow models choose the
  detour like the truth. With a strong time preference (<= 0.98) the shortcut is right and every model takes it; with
  none (gamma = 1) the detour wins by so much that every model picks it. LeWM is deterministic per start, so its
  bootstrap intervals are degenerate. Tables `route_discounted{,_values}`, figure `route_discounted`.

## DF wall-correction pilot, round 1 (job `reverse-mountain`, stopped by its gate 2026-12-07 23:44 IST)

Design: `fmjepa/teleport_ft.py` (docstring; rules fixed before results). Real episodes: 50 with DF's actor-critic pi0
(sampled actions, random start / goal, stuck cutoff) + 100 exploration episodes (random direction held 10 decisions),
15 held out: 13,183 training rows (0.65% of the original data; 5,538 blocked decisions, 51 teleports), 1,318 held out.
Fine-tuning from WM0 (TA5_dfseqflow_lam0.16) with the encoder frozen, 4,000 steps x (109 original + 19 new windows),
lr 5e-5, 1% warm-up, cosine to 0.1x: A = whole predictor (7.75M parameters, 17 it/s), B = first + last blocks + output +
action encoder (2.70M, 19 it/s). Checks at K = 2 (`v2/paper_data/teleport/ft_gate.*`, `v2/runs/teleport_ft/gate.json`):

| model | wall push h20 (true 1.50) | valid | exit-share TV | share (1,7)/(6,1)/(6,10) (true .35/.33/.33) | recorded ES h100 | held-out new ES | pi0 imagined success (real 0.41) | pass |
|---|---|---|---|---|---|---|---|---|
| WM0 | 5.64 | 0.810 | 0.103 | .45/.28/.27 | 0.173 | 5.49 | 1.00 | |
| A | **2.54** | 0.809 | 0.201 | .55/.23/.23 | 0.168 | **1.06** | **0.42** | no (TV) |
| B | 3.06 | 0.831 | 0.132 | .48/.27/.25 | 0.150 | 2.50 | 0.46 | no (wall, by 0.06) |

- The real data fixes most of what pi0 exploited: in both corrected models pi0's imagined success falls from 1.00 to
  0.42-0.46, its real success (0.41); wall push drops from 5.64 to 2.5-3.1; prediction on held-out real episodes improves
  2-5x; recorded-action drift is unchanged or better.
- A (whole predictor) also moves the exit shares toward the sealed (1,7) room (0.45 -> 0.55; TV 0.10 -> 0.20). The new
  data holds only 51 jumps, seen ~7 times each; with the whole predictor trainable they are likely over-fit. B keeps the
  exits (TV 0.13) but corrects walls slightly less (3.06 against the 3.0 bar).
- By the rule fixed before the run, no actor-critic was trained; next step is the user's call.

## DF wall-correction pilot, round 1b: + self-distillation anchor (job `whiskey-peak`, 2026-12-08)

The user, after round 1's gate: "You decide what is optimal make sure your solution is general one that can be applied to
any problem". Chosen fix (general, no knowledge of which transitions are stochastic): on the replayed original windows,
+ beta x ||student x-prediction - frozen WM0 x-prediction||^2 at the same noisy input / noise level / history noise /
context (Learning-without-Forgetting-style functional anchor, beta = 1). Replay with true targets anchors a stochastic
transition only through one sampled outcome; the teacher's prediction is a low-variance anchor for every replayed
transition. Everything else as round 1 (same data, variants, steps, lr, gate rule). The rewritten loss reproduces
lewm_fm's training loss exactly at step 0 (0.006274 vs 0.006274). Tables `ft_gate_distill.*`, `v2/runs/teleport_ft2/`.

| model | wall push h20 (true 1.50) | valid | exit-share TV | share (1,7)/(6,1)/(6,10) | recorded ES h100 | held-out new ES | pi0 imagined (real 0.41) | pass |
|---|---|---|---|---|---|---|---|---|
| WM0 | 5.64 | 0.810 | 0.103 | .45/.28/.27 | 0.173 | 5.49 | 1.00 | |
| A + anchor | **2.62** | 0.803 | **0.134** | .48/.27/.25 | 0.164 | 1.72 | 0.44 | **yes** |
| B + anchor | 3.26 | 0.824 | 0.117 | .46/.27/.27 | 0.141 | 2.75 | 0.50 | no (wall) |

- The anchor removes A's exit distortion (TV 0.20 -> 0.13, (1,7) share 0.55 -> 0.48) while keeping most of its wall fix
  (2.54 -> 2.62) and its on-policy gain (held-out ES 1.06 -> 1.72, WM0 5.49). Winner A + anchor
  (TA5_dfseqflow_lam0.16_ftdA); pi1 trains in it with pi0's recipe; real checks follow in a CPU job.
- Decision rule for extending the pilot to seq-flow and LeWM (the user, 2026-12-08: "If this works submit 1 job with both
  seq flow and lewm aswell on 1 a6000"), fixed before pi1's real checks (job mt-colubo) were read: "works" = pi1's real
  success averaged over its 4 checks (3,750 / 7,500 / 11,250 / 15,000) is above pi0's (0.262). Reported alongside:
  final success, teleport entries, imagined - real gap.

### Result: pi1 in the corrected DF model (CPU checks, job `mt-colubo`, done 2026-12-08 02:01 IST)

| policy | 3,750 | 7,500 | 11,250 | 15,000 (500 eps, 95% CI) | mean of 4 | teleport | trapped | imagined |
|---|---|---|---|---|---|---|---|---|
| pi0 (offline WM0) | 0.075 | 0.175 | 0.390 | 0.406 (0.36-0.45) | 0.262 | 0.50 | 0.23 | 1.00 |
| **pi1 (corrected WM1)** | **0.510** | **0.590** | **0.670** | **0.654 (0.61-0.69)** | **0.606** | **0.20** | **0.07** | 0.99 |

Per task at 15,000 (success / teleported): task 1 0.37 / 1.00 -> 0.30 / 1.00; task 2 0.98 / 0 -> 1.00 / 0; **task 3 0.46 /
1.00 -> 1.00 / 0**; **task 4 0.22 / 0.48 -> 0.97 / 0**; task 5 0 / 0 -> 0 / 0. Tables `ft_ac_distill.*`, figure `ft_ac_distill`.
- By the rule fixed before the checks (mean of the 4 checks above pi0's 0.262): it works (0.606), at every checkpoint.
- pi1 learned teleporter avoidance where a detour exists within reach: on tasks 3 and 4 it never enters a teleporter
  and almost always succeeds; pi0 entered one in 100% / 48% of episodes and was trapped in 54% / 26%. On task 1 both
  still take the teleporter (the detour is 79 decisions); task 5 (detour 96 decisions) is still unsolved: pi1 imagines
  reaching it through a teleporter (imagined jumps 0.88) but does not teleport in reality, so an imagination gap remains
  there (overall imagined 0.99 vs real 0.65, down from 1.00 vs 0.41).
- Next (the user's instruction): the same round for seq-flow and LeWM in one A6000 job (`baterilla`).

### The same round for seq-flow and LeWM (job `cactus-island`, done 2026-12-08 04:00 IST)

Same procedure as DF round 1b (own pi0 collects 50 + 100 exploration episodes, A / B with the anchor, the same gate
rule). LeWM is fine-tuned with its own model class and loss (le-wm lejepa_forward) in our loop (the user: "No this is
fine"). Tables `ft_gate_distill_{sf,lw}.*`, runs `v2/runs/teleport_ft2_{sf,lw}`.

| model | wall push h20 (true 1.50) | valid / TV | held-out new ES | pi0 imagined success (pi0 real) | pass |
|---|---|---|---|---|---|
| seq-flow WM0 | 4.84 | 0.80 / 0.09 | 4.42 | 0.93 (0.21) | |
| seq-flow A + anchor | 2.94 | 0.80 / 0.12 | 1.24 | **0.17** | yes -> pi1 trained |
| seq-flow B + anchor | 3.27 | 0.81 / 0.10 | 1.66 | 0.70 | no (wall) |
| LeWM WM0 | 5.28 | 0.00 / - | 7.17 | 0.96 (0.16) | |
| LeWM A + anchor | 3.17 | 0.00 / - | 0.57 | **0.58** | no (wall) |
| LeWM B + anchor | 3.32 | 0.00 / - | 0.70 | 0.59 | no (wall) |

- After the correction, the old policy's imagined success matches its real success for both flow models (DF 0.44 vs
  0.41, seq-flow 0.17 vs 0.21) but not for LeWM (0.58 vs 0.16), although LeWM's walls and held-out error improved as
  much. Likely reason: LeWM's jump prediction still lands between the exits, never in the trap, so the teleporter stays
  exploitable in its model. This is model-level evidence for the flow models independent of any new policy.
- LeWM missed the absolute wall bar (3.0, set from DF's numbers) narrowly (3.17), so by the pre-set rule it gets no pi1.
  A relative bar (remove >= half of the excess push) would pass all three (DF 0.27, seq-flow 0.43, LeWM 0.44 of WM0's
  excess). Whether to train LeWM's pi1 anyway (as a documented deviation) is the user's call.
- Decision (the user, 2026-12-08): "Train LeWM anyway, then run checks for both" -> LeWM pi1 in variant A (job
  `onigashima`, 42 min, a recorded deviation: `v2/runs/teleport_ft2_lw/deviation.txt`, and in the table caption).

### Result: pi1 for seq-flow and LeWM (CPU checks, job `kuma`, done 2026-12-08 14:31 IST)

Same checks as pi0's and DF's pi1 (40 episodes per task at 3,750 / 7,500 / 11,250, 100 per task at 15,000, CPU fp32).
Tables / figures `ft_ac_distill_{sf,lw}.*` (DF: `ft_ac_distill.*`).

| model | pi0 real, 4 checks | pi1 real, 4 checks | mean pi0 -> pi1 | final (500 eps) pi0 -> pi1 | teleport pi0 -> pi1 (final) | trapped |
|---|---|---|---|---|---|---|
| DF seq-flow | .075 / .175 / .390 / .406 | .510 / .590 / .670 / .654 | 0.262 -> **0.606** | 0.406 -> **0.654** | 0.50 -> 0.20 | 0.23 -> 0.07 |
| seq-flow | .295 / .220 / .285 / .212 | .475 / .455 / .455 / .200 | 0.253 -> **0.396** | 0.212 -> 0.200 | 0.50 -> 0.00 | 0.24 -> 0.00 |
| LeWM (gate deviation) | .075 / .195 / .165 / .160 | .145 / .285 / .350 / .364 | 0.149 -> **0.286** | 0.160 -> **0.364** | 0.40 -> 0.40 | 0.17 -> 0.19 |

- By the pre-set "works" rule (mean of the 4 checks above pi0's) the round works for all three models.
- Only the flow models' policies learned to avoid the teleporters (DF 0.50 -> 0.20, seq-flow 0.50 -> 0.00); LeWM's
  pi1 teleports as often as pi0 (0.40). LeWM's model has no trap outcome (valid 0.00), so its gains come from the walls
  alone: task 2 0.00 -> 0.98, task 4 0.00 -> 0.30.
- Seq-flow pi1 peaks early (0.475 at 3,750) and falls to 0.200 at 15,000, solving only task 2. Diagnosis from where
  the failed real episodes end (cell (row, col); `episodes[].final_xy` in the eval files):
  - It never teleports and is never trapped, and the teleport-avoiding oracle solves 0.99 of these tasks, so avoidance
    is not the cost. It walks into walls its corrected model still lets it pass, and stays there; imagined success 0.97.
  - Tasks 1 and 5 (goal (7,1)): all 200 final episodes end at (7,6), against the one-cell wall (7,5) that separates
    it from the goal; 0 % at every checkpoint (imagined 1.00 at 3,750 without any detected one-step jump: the model
    lets the agent slide through). DF's corrected model has the same hole (DF pi1 task 5: 100 / 100 end at (7,6)); DF
    kept gambling on the teleporter on task 1 (0.30), seq-flow dropped it, so it lost task 1 too.
  - Task 3: 40 / 40 at 11,250, then all 100 end at (6,6) at 15,000. Task 4: from 7,500 most stop at (6,1) / (7,2). DF
    solves both (1.00 / 0.97): new holes found late, the usual model-exploitation pattern.
  - Seq-flow's correction was weaker than DF's: wall push 4.84 -> 2.94 (true 1.50), 57 % of the excess removed,
    against DF's 73 %. The round's 135 episodes (random starts; ~4,800 blocked decisions spread over the maze) did not
    cover the walls the new policy later targets; pi0 rarely pushed there because it teleported.
  - pi1's own failures are exactly the missing data (200 episodes pressed against (7,5), 100 at (6,6)): a second round
    collected with pi1 is the Dreamer-style fix. Not run.
- Final ranking after the round: DF 0.654, LeWM 0.364, seq-flow 0.200 (before: DF 0.406, seq-flow 0.212, LeWM 0.160).
  On final success alone the round is not a flow-vs-LeWM win; the flow-specific effect is the teleporter avoidance.

### Dreamer-style online correction (job `robin`, submitted 2026-12-08)

Round 2 as a second big batch (job `sanji`) was cancelled after 11 minutes: the user asked to "collect and train with a
higher freq" and to "use the same sort of setup as dreamer". `fmjepa/teleport_online.py` (rules in its docstring, fixed
before any result) starts from WM0 + pi0 and runs 15,000 steps of one world-model update + one actor-critic update (both
continue; Dreamer trains both every step), collecting 5 episodes with the current policy every 500 steps: one episode
per 100 gradient steps as Dreamer v1, 150 episodes in all, the same real-data budget as round 1. Only policy episodes
(sampled actions; no separate exploration episodes); real windows drawn uniformly from everything collected so far;
the offline data is the prefill at a fixed 85 % of each model batch; no anchor to WM0 (the user: "not required mostly it's learning on policy it shouldn't drift to far"); constant learning rate. robin failed in its smoke check (HDF5 SWMR handle conflict, fixed); rerun as `nami`.
Comparison: the online policy vs pi1 (same 150 episodes, one big batch) and pi0. "Works" = online mean of the 4 checks
> pi1's.

### Imagination GIFs with the goal, and walls after correction (job `brook-2`, 2080 Ti, float32, done 2026-12-08)

`fmjepa/teleport_gif.py` (clip rule in its docstring): OGBench task 1, seed 101000, the teleport-taking oracle's 59
actions, open loop from the start frame; goal drawn. In this clip neither the offline nor the corrected models cross
walls noticeably (imagined positions inside a wall ≤ 0.017); the long lines are teleport jumps to the three exits. The
old 100-decision VAL clip (`imagination_k4*`) did show wall crossings: samples that landed on another exit keep
following actions meant for the true path. Re-rendered with the corrected models (`imagination_k4*_ft`), seq-flow's
samples either follow the true path or stay in the sealed room. Wall push (before: job `ohara`, `drift_summary`;
after: this job, `drift_summary_ft`; brook-2 ran on a 2080 Ti in float32, and a float32 rerun of the offline models
differed from ohara by at most 0.04 on these columns):

| model | push at 20 decisions (true 1.50) | inside a wall at 20 | spurious leap by 20 |
|---|---|---|---|
| LeWM | 5.27 → 3.16 | 0.20 → 0.06 | 0.46 → 0.04 |
| seq-flow K=4 | 4.97 → 2.88 | 0.32 → 0.11 | 0.33 → 0.04 |
| DF seq-flow K=4 | 5.48 → 2.59 | 0.22 → 0.06 | 0.23 → 0.01 |

The README now leads with `imagination_goal_*_ft.gif`.

Redrawn (job `kozuki`, CPU, from `v2/runs/teleport_gif/clip.json`): a jump (> 2 units in one decision) now breaks the path and shows as a dotted arc to a ring where it lands, so teleports no longer read as straight lines through walls. LeWM's path is then visibly a chain of imagined leaps (left teleporter -> middle teleporter -> top room), landing on no exit.

Three tasks in one GIF (job `hiyori`, redraw `momonosuke`): the same clip rule per task gives task 1 (seed 101000, 59
decisions; unchanged), task 3 (seed 103000, 8) and task 4 (seed 104001, 11), the true exit next to the goal in each.
`imagination_goal{,_ft}.gif` shows the three models side by side with one legend inside the frame, the tasks in turn,
looping (the README's is `_ft`). Corrected models, samples reaching the goal on tasks 1 / 3 / 4: seq-flow 0.62 / 0.12 /
0.50, DF 0.00 / 0.12 / 0.25, LeWM 0 / 0 / 0; flows never inside a wall, LeWM 0.02 / 0.25 / 0.18 of its positions.
Before / after stills per task: `imagination_goal_compare_task{1,3,4}`.

### Where seq-flow's corrected policy gets stuck (from the eval files, no new compute)
Seq-flow pi1 never teleports, but it does not take detours either: at 15,000 updates its failed episodes end at the same
wall cells (task 1 and 5: (7,6); task 3: (6,6); task 4: (6,1) / (7,2)), where its corrected model still predicts jumps
that land on no exit (imagined success 91-100%, imagined jumps 63-100% "none" on tasks 1, 4, 5). It solved task 3 by the
detour at 11,250 (40/40) before losing it. Training logs of seq-flow pi1 and DF pi1 are alike (critic converged, same
returns, entropy, imagined success), so the run is not broken: the policy exploits wall errors left after one round.
DF pi1 genuinely takes the detour on tasks 3 and 4 (100% / 97%, no teleport; oracle through the teleporter 46-49%), still
teleports on task 1, and is stuck at (7,6) on task 5. Paper revision 2 now claims teleporter avoidance for DF's policy
only; seq-flow's 0% trap rate is described as getting stuck before a teleporter.

## Wide check: 500 random start-goal pairs (job `smoker`, CPU fp32, done 2026-12-08 21:28 IST)
`fmjepa/teleport_ac_wide.py` (+ `_run.py`, `experiments/v2/teleport/ac_wide.sh`): the six final actor-critics (pi0 / pi1
x LeWM, seq-flow, DF) and both OGBench oracles on 500 (start, goal) cell pairs drawn uniformly (seed 0) from the 42 open
cells other than (1,7) and the two teleporter cells, start != goal, goal reachable without a teleporter (>= 2 cells; mean
11.0); one episode per pair, seed 300000 + pair, identical for every row. `fmjepa/teleport_env.py` now accepts a
(start_ij, goal_ij) task (OGBench task_info reset, same start noise). Table `v2/paper_data/teleport/ac_wide.{csv,md}`.

| policy | success (500) | teleporter on oracle route (160) | no teleporter (340) | entered teleporter | trapped |
|---|---|---|---|---|---|
| oracle avoiding | 0.964 | 0.975 | 0.959 | 0.00 | 0.00 |
| oracle taking | 0.778 | 0.394 | 0.959 | 0.32 | 0.19 |
| LeWM pi0 / pi1 | 0.404 / 0.618 | 0.219 / 0.225 | 0.491 / 0.803 | 0.12 / 0.14 | 0.04 / 0.08 |
| seq-flow pi0 / pi1 | 0.472 / 0.762 | 0.281 / 0.419 | 0.562 / 0.924 | 0.13 / 0.00 | 0.06 / 0.00 |
| DF pi0 / pi1 | 0.378 / 0.830 | 0.169 / 0.550 | 0.476 / 0.962 | 0.14 / 0.05 | 0.07 / 0.02 |

McNemar on the same pairs: DF pi0 vs LeWM pi0 20 vs 33 (p 0.098); seq-flow pi0 vs LeWM pi0 62 vs 28 (p 0.0004); DF pi1
vs LeWM pi1 117 vs 11, seq-flow pi1 vs LeWM pi1 94 vs 22 (both p < 1e-4); DF pi1 vs pi0 238 vs 12.
- The OGBench 5-task headline (DF pi0 40.6% vs LeWM 16.0%) does not hold over random pairs: it was task 2.
- After correction both flow policies are clearly better, most where the teleporter is the risk (DF 55% vs LeWM 22.5%,
  above the teleporter-taking oracle's 39%), and seq-flow pi1 (20.0% on the 5 tasks, stuck at walls there) succeeds on
  76% of random pairs and never enters a teleporter. Paper revision 2 now reports these as the policy results.
