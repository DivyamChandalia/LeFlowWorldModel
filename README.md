# LeFlowWorldModel

Flow-matching world models trained end-to-end from pixels with SIGReg: a stochastic predictor for
[LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM).

<p align="center">
  <img src="paper/figs/v2/teleport/imagination_views4b_ft.gif" width="100%" alt="LeWM, seq-flow and DF seq-flow imagining OGBench's teleport maze, with the real and the imagined camera view">
</p>

<p align="center"><em>Imagination in OGBench's teleport maze, each model after one round of fine-tuning on real experience:
first an episode whose teleport comes early, then OGBench's tasks 1, 3 and 4. Each model gets the same start frame and the
actions of an oracle that drives to the goal (star) through a teleporter. LeWM predicts one future, landing between the
exits; the flow models sample sixteen, which split over the three exits, one of them a sealed trap. Left: the real camera
view. Beside each maze: the view decoded from the model's imagined latent by a decoder trained on its frozen encoder; for
the flow models, one sample per exit (1: the true exit), numbered in the maze.</em></p>

**Paper:** [latest manuscript](paper/main.pdf) (revision 2, scaling up) ·
[revision 1](paper/revision1.pdf)
(initial ideation and small-scale testing)

## What this is

LeWM trains an encoder and a deterministic latent predictor end-to-end from pixels, kept from collapsing by one
regulariser, SIGReg. A deterministic predictor regresses to the conditional mean, which in a stochastic environment
falls between the possible outcomes. We replace it with a conditional flow-matching sequence predictor, **seq-flow**,
trained jointly with the encoder under SIGReg, and a variant with a lightly noised history, **DF seq-flow** (diffusion
forcing, as in Dreamer 4). Everything is compared with LeWM at LeWM's scale, with its data, training code and official
Push-T checkpoint. Every model is a single training run.

## Results (revision 2)

**Failure modes.** Joint flow-matching and SIGReg training can reach a low prediction loss with a useless model in three
ways: global collapse, content-free latents (SIGReg weight too large) and dimensional collapse (weight too small). The
paper (Section IV) gives the symptoms, how to detect each, and how to avoid them.

**Equal on a deterministic task: Push-T.** 500 shared starts, LeWM's own planner and protocol; the flow models plan with
one Euler step ([`pusht_planning_500_k1.md`](v2/paper_data/pusht_planning_500_k1.md)).

| | LeWM (official) | seq-flow | DF seq-flow |
|---|---|---|---|
| state probe R² | 0.994 | 0.992 | 0.994 |
| planning success | 83.4% | 82.8% | 83.4% |

The differences are not significant (paired McNemar test: p = 0.83 and 1.0).

**Better on a stochastic task: OGBench's teleport maze.** A teleporter sends the agent to one of three exits at random;
one exit is a sealed cell from which the goal can never be reached.

| | LeWM | seq-flow | DF seq-flow |
|---|---|---|---|
| predicted landings on a real exit | 0% | 96% | 96% |
| predicted trap rate through the teleporter (true 51%) | 0% | 53% | 56% |
| error of predicted route success | 0.134 | 0.022 | 0.028 |
| success of a policy trained in the world model, before → after its fine-tuning (500 random start-goal pairs) | 40.4 → 61.8% | 47.2 → 76.2% | 37.8 → 83.0% |
| the same, on the 160 pairs with a teleporter on the shortest route | 21.9 → 22.5% | 28.1 → 41.9% | 16.9 → 55.0% |

- Only the flow models predict the random outcome, at its true frequencies, and foresee the trap.
- Goal-conditioned policies trained only inside each model are similar before fine-tuning.
- We fine-tune each world model once on real episodes and train a new policy from scratch inside it: the flow models' policies beat LeWM's (paired p < 10⁻⁴). The gain is
  largest where the teleporter is the risk: DF reaches 55% there, against 39% for an oracle that takes the teleporter.
- For reference, the oracle that avoids the teleporters succeeds on 96% of the pairs.

Tables: [`v2/paper_data/`](v2/paper_data/). Full write-up, with every job and decision:
[`experiments/v2/teleport/REPORT.md`](experiments/v2/teleport/REPORT.md).

## Repository layout

| Path | Contents |
|---|---|
| `fmjepa/lewm_fm.py` | model and training: encoder, seq-flow predictor, SIGReg, diffusion forcing, BatchNorm recalibration |
| `fmjepa/lewm_data.py`, `fmjepa/teleport_data.py` | data loaders (Push-T, teleport maze) |
| `fmjepa/probe_eval*.py` | state probes and outcome prediction |
| `fmjepa/plan_lewm.py` | exports seq-flow / DF seq-flow to LeWM's planner |
| `fmjepa/teleport_*.py` | teleport maze: data, actor-critic, route choice, fine-tuning on real experience, real-maze episodes, figures |
| `jepa.py`, `module.py` | LeWM model code from the upstream repository (MIT) |
| `experiments/v2/` | job scripts; `runs.tsv` and `teleport/runs.tsv` list every job with its exact command and result |
| `v2/paper_data/` | result tables (`.csv`, and `.md` with a caption) |
| `v2/runs/`, `v2/probes/` | training logs and evaluations (every real-maze episode); no checkpoints |
| `paper/` | LaTeX source, figures (`figs/v2/`), `build.sh` |
| `experiments/REPRODUCE_v1.md` | revision 1: data, commands and results of the small-scale study |

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# keep data, caches and checkpoints inside the repository
export HOME=$PWD/home STABLEWM_HOME=$PWD/home/.stable_worldmodel
export FMJEPA_CKPT=$STABLEWM_HOME/fmjepa_ckpt MPLCONFIGDIR=$PWD/home/.cache/matplotlib
# upstream code at the commits used (external/ is not tracked)
git clone https://github.com/lucas-maes/le-wm external/le-wm && git -C external/le-wm checkout 8edfeb3
git -C external/le-wm apply ../../experiments/v2/teleport/lewm_resume.patch   # optional: resume LeWM training
cp experiments/v2/le-wm/config/train/data/*.yaml external/le-wm/config/train/data/
git clone https://github.com/seohongpark/ogbench external/ogbench && git -C external/ogbench checkout 6eda274
# headless rendering of the maze: Mesa's software EGL from a repository-local conda environment
conda create -y -p home/glenv -c conda-forge --override-channels mesalib
```

The job scripts set the rendering variables themselves (`MUJOCO_GL=egl`, `LD_LIBRARY_PATH=home/glenv/lib`, llvmpipe,
512² shadow map). Renders must use this backend and shadow size to match the training frames.

## Reproducing revision 2

Run every script from the repository root as `bash <script> <LOGNAME>`; logs go to `v2/logs/<LOGNAME>/`, and each script
runs a smoke check at tiny sizes first. The jobs ran on one A6000, H100 or 2080 Ti GPU each, the real-maze checks on CPU
only. The registries `experiments/v2/runs.tsv` and `experiments/v2/teleport/runs.tsv` give each job's exact command,
hardware and output.

**Push-T** (scripts in `experiments/v2/`)

1. Data and checkpoint: LeWM's `pusht_expert_train` from the
   [LeWM collection](https://huggingface.co/collections/quentinll/lewm) into `$STABLEWM_HOME/datasets/` (decompress as
   in LeWM's README), and `hf download quentinll/lewm-pusht --local-dir $STABLEWM_HOME/checkpoints/hf_pusht`.
2. SIGReg-weight screen (2 epochs): `bash experiments/v2/pack.sh experiments/v2/screen_pusht_a6000x2.cmds <LOGNAME>`.
3. Final models (10 epochs) and probes: `final_pusht.sh`, and part B of `marineford.sh` for λ = 0.11.
4. Planning on 500 starts: `pusht_planning500.sh` (K = 4) and `pusht_planning500_k1.sh` (K = 1, reported).

**Teleport maze** (scripts in `experiments/v2/teleport/`, in order)

| Step | Script | Produces |
|---|---|---|
| data (CPU) | `data_ar5.sh` | OGBench's expert with each action held for 5 steps, one 64 px frame per decision |
| training | `train_ar5.sh` | LeWM (λ 0.13), seq-flow and DF seq-flow (λ 0.16), 10 epochs; probes, outcome prediction |
| policies | `ac.sh`, then `ac_final_cpu.sh` (CPU) | one actor-critic per model, trained in imagination |
| route choice | `route.sh`, `route_figs.sh` | predicted trap rate and route success |
| fine-tuning on real experience | `ft_df2.sh`, `ft_both.sh`, `ft_lewm_ac.sh`, then `ft_df_checks_cpu.sh`, `ft_checks_cpu.sh` | fine-tuned models and their new policies |
| policy evaluation (CPU) | `ac_wide.sh` | all six policies and both oracles on 500 random start-goal pairs |
| figures | `gifs.sh`, `view.sh`, `drift.sh` | the GIFs (`view.sh`: pixel decoders and the camera views), the imagination stills, wall drift |

**Paper.** `bash paper/build.sh` builds `paper/revision2.pdf` (and copies it to `paper/main.pdf`, the latest manuscript) with Tectonic, installed into a repository-local conda
environment on first use. The figures are drawn by `paper/figs/v2/make_lambda_fig.py` (Fig. 4),
`paper/figs/make_figs.py` (`fig_collapse_modes`, Fig. 3) and `fmjepa/teleport_gif_run.py v2/runs/teleport_gif
--figs-only` (Fig. 1).

## License

MIT (see [`LICENSE`](LICENSE)). `jepa.py` and `module.py` come from the upstream LeWM repository under its own MIT
licence ([`LICENSE_upstream_LeWM_MIT.txt`](LICENSE_upstream_LeWM_MIT.txt)).
