# LeFlowWorldModel: flow-matching JEPA world models trained with SIGReg

<p align="center">
  <img src="paper/figs/v2/teleport/imagination_goal_lewm_ft.gif" width="32%" alt="LeWM imagining OGBench's task 1 in the teleport maze">
  <img src="paper/figs/v2/teleport/imagination_goal_seqflow_k4_ft.gif" width="32%" alt="seq-flow (K=4) imagining OGBench's task 1 in the teleport maze">
  <img src="paper/figs/v2/teleport/imagination_goal_dfseqflow_k4_ft.gif" width="32%" alt="DF seq-flow (K=4) imagining OGBench's task 1 in the teleport maze">
</p>

<p align="center"><em>Open-loop imagination in the OGBench teleport maze, on OGBench's task 1 (goal: gold star), with
each model after one round of real-data correction. OGBench's oracle drives to the goal through a teleporter (dashed
circle). LeWM, the flow-matching seq-flow and the diffusion-forcing (DF) seq-flow (K = 4 flow steps) each get the same
start frame and the oracle's 59 actions; the agent's position is decoded from each model's latent by a probe. Black:
the true path, which this time lands on the exit next to the goal. LeWM imagines one deterministic future; the flow
models sample 8, which split over the teleporter's three exits, one of them the sealed trap room. A dotted arc is a
jump, and the ring marks where it lands. Before and after correction: <a href="paper/figs/v2/teleport/imagination_goal_compare.png">imagination_goal_compare.png</a>.</em></p>

This repository replaces the deterministic predictor of [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) with
a conditional flow-matching predictor (**seq-flow**), trained jointly with the encoder under the SIGReg regulariser,
optionally with diffusion forcing on the history (**DF seq-flow**). It compares them with LeWM on Push-T, a
deterministic task, and on OGBench's pointmaze-teleport maze, where a teleporter sends the agent to one of three exits
at random and one exit is a sealed room.

- **v2 (this branch)**: a rerun at LeWM's scale (LeWM's own data, training code and official Push-T checkpoint),
  the teleport maze at the agent's decision rate, policies trained inside each world model, and a round of real-data
  correction of each model. Code, job commands and result data are here; the text is not yet in the paper.
- **v1**: the current draft, **"Training Self-Supervised Flow-Matching World Models with SIGReg: Collapse Modes, a
  Recipe, Branching, and Endpoint Optimism in Planning"** ([`paper/main.pdf`](paper/main.pdf), LaTeX in
  [`paper/`](paper/)), trained on one 4 GB GPU. See [v1](#v1-the-current-draft) below.

All v2 numbers come from one training seed per model.

## v2 results

### Push-T: parity with LeWM

LeWM is the official checkpoint ([quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht)). seq-flow and DF
seq-flow are trained on LeWM's Push-T data for 10 epochs. A 2-epoch screen of λ (the SIGReg weight) picked 0.04 by a
probe rule fixed in advance. Finals at λ = 0.11 were added by choice, and the planning comparison uses those. Planning
uses LeWM's own `eval.py` and protocol (CEM 300 × 30, horizon 5, goal 25 steps ahead, budget 50) on the same
500 starts for every model ([`v2/paper_data/pusht_planning_500.md`](v2/paper_data/pusht_planning_500.md)):

| model | planning success (500 starts) | 95% interval | McNemar p vs LeWM | RBF probe score |
|---|---|---|---|---|
| LeWM (official) | 83.4% | 79.9–86.4 | | 0.9945 |
| seq-flow, λ = 0.11 | 82.4% | 78.8–85.5 | 0.68 | 0.9923 |
| DF seq-flow, λ = 0.11 | 82.4% | 78.8–85.5 | 0.69 | 0.9936 |

The probe score is the mean test R² of RBF probes from frozen latents to agent position, block position and block
angle ([`v2/paper_data/pusht_final_rbf_probes.md`](v2/paper_data/pusht_final_rbf_probes.md)). On this deterministic
task the flow predictor neither gains nor loses against LeWM.

### Teleport maze: the flow models represent the random outcome, LeWM does not

Training data: OGBench's pointmaze-teleport expert, regenerated with each action held for 5 steps and one frame stored
per decision. Every action in a model step is then chosen before the jump, so no action leaks which exit came up. The
models are LeWM (its own `train.py`, λ 0.13), seq-flow and DF seq-flow (λ 0.16), 10 epochs each.

**Exit prediction** on the 1,222 held-out windows that contain a jump. The flow models draw 16 samples each; LeWM has
one prediction ([`v2/paper_data/teleport/ar5_lam0.16_table.md`](v2/paper_data/teleport/ar5_lam0.16_table.md)):

| model | predictions landing on an exit | exits reached per window | exit shares (true 0.35 / 0.33 / 0.33) | energy score / copy baseline |
|---|---|---|---|---|
| LeWM | 0.00 | 0.00 | none: lands between the exits | 0.836 |
| seq-flow | 0.96 | 2.97 | 0.37 / 0.30 / 0.33 | 0.492 |
| DF seq-flow | 0.96 | 2.98 | 0.38 / 0.31 / 0.32 | 0.493 |

**Policies trained in imagination.** One goal-conditioned actor-critic per model is trained only inside that model
(15,000 updates), then run in the real maze on OGBench's 5 tasks, 100 episodes each
([`v2/paper_data/teleport/ac_final.md`](v2/paper_data/teleport/ac_final.md)). Every model believes its policy succeeds
almost always (imagined 0.96–1.00), but in reality:

| policy | real success | enters a teleporter | ends trapped in the sealed room |
|---|---|---|---|
| LeWM | 0.160 | 0.40 | 0.17 |
| seq-flow (K = 2) | 0.212 | 0.50 | 0.24 |
| DF seq-flow (K = 2) | 0.406 | 0.50 | 0.23 |
| oracle that avoids teleporters | 0.990 | 0 | 0 |
| oracle that takes teleporters | 0.582 | 0.80 | 0.41 |

**Route choice in imagination.** Each model predicts how two fixed routes (OGBench's oracle through the teleporter, or
around it) succeed from the real start frames, then picks one
([`v2/paper_data/teleport/route_choice.md`](v2/paper_data/teleport/route_choice.md),
[`route_discounted.md`](v2/paper_data/teleport/route_discounted.md)):

- The flow models predict the trap: through the teleporter they expect 0.53–0.56 of runs to end in the sealed room
  (true 0.51). LeWM expects 0.00.
- Mean error of the predicted success rate: 0.022–0.028 for the flow models, 0.134 for LeWM.
- Scoring routes by discounted success (γ = 0.995, the policies' discount), every flow model picks the true best
  route on all 4 tasks. LeWM takes the teleporter on 2 of them, with a regret of 0.117.

**One round of real-data correction.** Each model's policy collects 150 real episodes (50 with the policy, 100
exploratory). The predictor is then fine-tuned on them, with the encoder frozen, the original data replayed and a
self-distillation anchor to the original model. A gate measures walls, exits and held-out error, and a new policy is
trained from scratch in the corrected model
([`ft_ac_distill*.md`](v2/paper_data/teleport/), [`ft_gate_distill*.md`](v2/paper_data/teleport/)):

| model | real success, mean of 4 checks: before → after | final, 500 episodes: before → after | enters a teleporter (final) |
|---|---|---|---|
| DF seq-flow | 0.262 → 0.606 | 0.406 → 0.654 | 0.50 → 0.20 |
| seq-flow | 0.253 → 0.396 | 0.212 → 0.200 | 0.50 → 0.00 |
| LeWM ¹ | 0.149 → 0.286 | 0.160 → 0.364 | 0.40 → 0.40 |

¹ LeWM's corrected model missed the gate's wall threshold (3.17 against < 3.0); its new policy was trained anyway, a
recorded deviation.

- In imagination, the corrected models walk through walls much less often. Pushing into a wall for 20
  decisions (512 held-out cases, true displacement 1.50)
  ([`drift_summary.md`](v2/paper_data/teleport/drift_summary.md) before,
  [`drift_summary_ft.md`](v2/paper_data/teleport/drift_summary_ft.md) after):

  | model | predicted displacement | imagined position inside a wall | spurious jump (> 2 units) |
  |---|---|---|---|
  | LeWM | 5.27 → 3.16 | 0.20 → 0.06 | 0.46 → 0.04 |
  | seq-flow (K = 4) | 4.97 → 2.88 | 0.32 → 0.11 | 0.33 → 0.04 |
  | DF seq-flow (K = 4) | 5.48 → 2.59 | 0.22 → 0.06 | 0.23 → 0.01 |

  The walls are not fully fixed: the predicted displacement is still about twice the true one.
- Only the flow models' policies learned to avoid the teleporters; LeWM's model still has no trap outcome.
- seq-flow's corrected policy peaks early (0.475 after 3,750 updates), then falls to 0.200 by 15,000. It walks into
  walls that its corrected model still lets it pass in imagination.
- The full write-up, with every job and decision: [`experiments/v2/teleport/REPORT.md`](experiments/v2/teleport/REPORT.md).

## Layout

| Path | Contents |
|---|---|
| `jepa.py`, `module.py` | LeWM model code from the upstream repository (MIT, see `LICENSE_upstream_LeWM_MIT.txt`) |
| `fmjepa/lewm_fm.py` | training: encoder, flow-matching sequence predictor, SIGReg, diffusion forcing, BatchNorm recalibration |
| `fmjepa/lewm_data.py`, `teleport_data.py` | LeWM-format HDF5 loaders (Push-T, teleport maze) |
| `fmjepa/probe_eval.py`, `probe_eval_teleport.py` | RBF probes; exit prediction (branching) in the teleport maze |
| `fmjepa/plan_lewm.py` | exports seq-flow / DF seq-flow to LeWM's planner (`eval.py`) |
| `fmjepa/gen_teleport_ar5.py`, `render_teleport_ar5_h5.py` | decision-rate teleport data: generation and rendering |
| `fmjepa/teleport_*.py` | teleport analyses, actor-critic (`teleport_ac*.py`), route choice (`teleport_route.py`), real-data correction (`teleport_ft.py`), real-maze episodes (`teleport_env.py`) |
| `experiments/v2/` | v2 job scripts. `runs.tsv` (Push-T) and `teleport/runs.tsv` have one row per job: what it ran, its result, its exact command |
| `experiments/v2/le-wm/` | the two data configs added to LeWM's code for the teleport maze |
| `v2/paper_data/` | v2 result tables (`.csv` + `.md` with a caption) |
| `v2/runs/`, `v2/probes/`, `v2/analysis/` | per-run training logs, evaluations (every real episode), configs; no checkpoints |
| `paper/figs/v2/` | v2 figures |
| `experiments/runs.tsv`, `experiments/evaluate.sh`, `paper/data/`, `fmjepa/runs/`, `fmjepa/logs/` | v1 commands and results |

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# keep data, caches and checkpoints inside the repository
export HOME=$PWD/home STABLEWM_HOME=$PWD/home/.stable_worldmodel
export FMJEPA_CKPT=$STABLEWM_HOME/fmjepa_ckpt MPLCONFIGDIR=$PWD/home/.cache/matplotlib
# upstream code at the commits used (external/ is not tracked)
git clone https://github.com/lucas-maes/le-wm external/le-wm && git -C external/le-wm checkout 8edfeb3
git -C external/le-wm apply ../../experiments/v2/teleport/lewm_resume.patch   # optional: resume from a full Lightning checkpoint
cp experiments/v2/le-wm/config/train/data/*.yaml external/le-wm/config/train/data/
git clone https://github.com/seohongpark/ogbench external/ogbench && git -C external/ogbench checkout 6eda274
```

Rendering the maze and running real-maze episodes is headless MuJoCo through Mesa's software EGL. The v2 machines had
no system libEGL, so Mesa comes from a repository-local conda environment:

```bash
conda create -y -p home/glenv -c conda-forge --override-channels mesalib
```

The job scripts set the matching variables (`MUJOCO_GL=egl`, `LD_LIBRARY_PATH=home/glenv/lib`, llvmpipe). They render
with a 512² shadow map: later renders must use the same backend and shadow size as the training data.

## Reproducing v2

Every result was produced by a job script run from the repository root, as `bash <script> <LOGNAME>`; logs go to
`v2/logs/<LOGNAME>/`. The registries `experiments/v2/runs.tsv` and `experiments/v2/teleport/runs.tsv` give, for every
job, the exact command, the GPU, and what it produced. Jobs ran on single A6000 or H100 GPUs, and the real-maze checks
ran on CPU only. Each script runs a smoke check at tiny sizes before the full run.

**Push-T**
1. Data and checkpoint: LeWM's `pusht_expert_train` from the [LeWM collection](https://huggingface.co/collections/quentinll/lewm)
   into `$STABLEWM_HOME/datasets/` (decompress as in LeWM's README), and the official model:
   `hf download quentinll/lewm-pusht --local-dir $STABLEWM_HOME/checkpoints/hf_pusht`.
2. λ screen, 2 epochs: `bash experiments/v2/pack.sh experiments/v2/screen_pusht_a6000x2.cmds <logdir>`.
3. Probe-based λ choice and the final runs: `experiments/v2/final_pusht.sh`. The λ 0.11 finals and probes are part B of
   `experiments/v2/marineford.sh`.
4. Planning: `experiments/v2/pusht_planning.sh` (50 starts) and `experiments/v2/pusht_planning500.sh` (500 starts).
   Tables: `experiments/v2/pusht_planning_table.py`. Figures: `experiments/v2/make_figs_v2.py`.

**Teleport maze**, in order (all scripts in `experiments/v2/teleport/`):

| step | script | produces |
|---|---|---|
| data (CPU) | `data_ar5.sh` | `pointmaze_teleport_ar5_{train,val}.h5` (OGBench expert at action repeat 5, rendered at 64 px) |
| training | `train_ar5.sh` (`resume_ar5.sh` to resume LeWM) | LeWM λ 0.13, seq-flow and DF seq-flow λ 0.16, 10 epochs; probes and exit-prediction tables |
| policies | `ac.sh`, `ac_k.sh 4` | K selection, actor-critics (K = 2 and K = 4) |
| policy checks (CPU) | `ac_final_cpu.sh` | real-maze success, 500 episodes per policy; `ac_*` tables |
| drift | `drift.sh` | open-loop drift, wall push |
| route choice | `route.sh`, `route_figs.sh` | `route_*` tables and figures |
| correction, DF | `ft_df2.sh`, then `ft_df_checks_cpu.sh` | corrected DF model, its new policy and its checks |
| correction, seq-flow and LeWM | `ft_both.sh`, `ft_lewm_ac.sh`, then `ft_checks_cpu.sh` | the same for the other two models |
| GIFs, drift after correction | `gifs.sh` | `imagination_goal_*` GIFs (before / after), `drift_*_ft` |

`ft_df.sh` is the first correction round without the anchor, which failed its gate. `dynamics.sh`, `bias.sh`,
`reeval.sh`, `final.sh` and `final_lam016.sh` are the analyses and runs on the original per-step OGBench data, kept in
the report.

## v1 (the current draft)

Everything in v1 ran on one 4 GB GPU at 112 px. Models and caches are stored under `~/.stable_worldmodel/`
(checkpoints in `~/.stable_worldmodel/fmjepa_ckpt/`).

### Data

- **Push-T**: 500 episodes of 101 frames at 224 px, collected with stable-worldmodel's own Push-T collection policy
  (`WeakPolicy`, random actions near the block):
  ```bash
  python fmjepa/collect_pusht.py 500 ~/.stable_worldmodel/pusht_expert_train.h5
  python fmjepa/prep_data.py        # 112 px cache in ~/.stable_worldmodel/fmjepa_cache
  ```
  The paper's file was collected the same way, but its seed was not recorded and the file is not distributed here
  (SHA-256 `fde403f2551c6143560dd31d440c9bd3ca71f725d510c06f8b38e26d4830095a`; available from the author on request).
  A from-scratch reproduction therefore uses a newly collected dataset: the protocol is the same, but its numbers are
  not expected to match the paper's exactly, and the paper's seed spreads (measured on one fixed dataset) do not bound
  that difference.
- **Teleport maze**: OGBench `pointmaze-teleport-navigate-v0`, rendered to 64 px with the agent-tracking camera
  (`fmjepa/assets/point_visual.xml`), keeping episodes that contain a teleport:
  ```bash
  python -c "import ogbench; ogbench.download_datasets(['pointmaze-teleport-navigate-v0'])"   # -> ~/.ogbench/data/pointmaze-teleport-navigate-v0{,-val}.npz
  MUJOCO_GL=egl python fmjepa/prep_vpt.py 80 25   # 80 training, 25 validation episodes
  ```
  Rendering is headless through MuJoCo's EGL backend (`MUJOCO_GL=egl`, needs the system EGL library, e.g. `libegl1`).
- **Official LeWM checkpoint** (only for the angle comparison in Sec. VI): `weights.pt` and `config.json` from
  [huggingface.co/quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) in
  `~/.stable_worldmodel/checkpoints/hf_pusht/`.

### Reproducing v1

**Redraw the paper's figures from the bundled results** (no training needed):
```bash
cd paper/figs && python make_figs.py
OUT=tele_samples.pdf python teaser_plot.py ../../fmjepa/runs/tele_samples_T58_K16_fixed.npz ../../fmjepa/runs/tele_samples_TR_lewm037_fixed.npz
```
A few panels (Fig. 4, 5a,b, 6, 9) plot values typed into `make_figs.py` from the evaluation logs in `fmjepa/logs/`; the
comment above each value, and the end of `experiments/evaluate.sh`, name the source.

**Rerun from scratch.** Training and evaluation write into `fmjepa/runs/`, `fmjepa/logs/` and `paper/data/`, which hold
the archived results above, and into `~/.stable_worldmodel/` (data caches, checkpoints) and `~/.ogbench/`. Work in a
copy, with its own home directory, so neither the archive nor existing caches are touched:
```bash
cp -r LeFlowWorldModel LeFlowWorldModel-rerun && cd LeFlowWorldModel-rerun
export HOME=$PWD/home && mkdir -p $HOME/.stable_worldmodel   # caches, checkpoints and OGBench data go here
```
1. **Data**: as in [Data](#data) above.
2. **Train** the models in [`experiments/runs.tsv`](experiments/runs.tsv), from the repository root:
   ```bash
   tail -n +2 experiments/runs.tsv | cut -f1,4 | while IFS=$'\t' read -r run cmd; do $cmd > fmjepa/logs/$run.log 2>&1; done
   ```
   Training writes `fmjepa/runs/<run>/` (metrics) and `$HOME/.stable_worldmodel/fmjepa_ckpt/<run>.pt`. The `used_in`
   column says which figure or section each model feeds; train only those you need. A 20k-step Push-T model takes a
   few hours on a 4 GB laptop GPU.
3. **Evaluate**: run the command behind each result, in the order of the paper, and keep its output in a fresh log
   (several diagnostics print their results only to the terminal):
   ```bash
   RERUN_IN_COPY=1 bash experiments/evaluate.sh 2>&1 | tee fmjepa/logs/rerun_evaluate.log
   ```
   Blocks are independent; the script refuses to run in the original checkout, marked by `ARCHIVED_RESULTS`.
4. **Figures**: update the typed-in values listed at the end of `evaluate.sh` from `rerun_evaluate.log` (the other
   files in `fmjepa/logs/` of the copy are the archived logs), then redraw as above.

## Notes

- Evaluations recalibrate BatchNorm statistics with only the BatchNorm layers in train mode (`recalib_bn` in
  `fmjepa/lewm_fm.py`). An earlier version left LeWM's predictor dropout active during recalibration, which made LeWM
  evaluations random from run to run (paper, Appendix A). All reported LeWM results at the reported weights use the
  fixed version; the v1 4k-step λ screen predates it.
- Planning success has a large run-to-run spread (up to 14 points between planning seeds of one model in v1), so
  compare models over many starts and seeds; the v2 Push-T comparison uses 500 shared starts.

## License

MIT (see [`LICENSE`](LICENSE)). `jepa.py` and `module.py` come from the upstream LeWM repository under its own MIT
licence (`LICENSE_upstream_LeWM_MIT.txt`).
