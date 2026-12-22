# Catching Broken Dreams: Visual Consistency-Guided Reinforcement Learning in World Models

**Authors:** Tiansheng Dai, Yiru Wu (New York University). Course final project, Agent Track, research project.

**Final report:** [`paper_rss2027/main.pdf`](paper_rss2027/main.pdf)

## Final Project Overview & Branch Guide

A policy trained by RL inside a learned world model can exploit the model's errors: it squeezes a rigid block until it deforms, or
tears a rope, and still collects reward. Visual Consistency-Guided RL (VCG-RL) segments the objects in every dreamed frame with SAM 3,
checks that they still behave like real objects, and ends the episode as a failure when a check raises an alarm. The thresholds of the
report's five checks (SHAPE, MOTION, AREA, CONN, DRIFT) come from real robot episodes only.

### Branch Guide

| branch | what it has |
|---|---|
| [`ood-detect`](https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/ood-detect) (this branch) | **The final project**: detectors, RL in the world models, analysis and figure scripts, report source and PDF |
| [`main`](https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/main) | Milestone 1: literature reading notes and the early exploration (teleoperation, MPPI, template fitting, five-frame GRU) |

The two branches have separate histories and are not meant to be merged.

### VCG-RL Code Map

| path | what it is |
|---|---|
| `ood/` | PushT and general object-level checks. `general/`: the report's SHAPE (mask VAE) and MOTION (GRU over mask latents) checks. `online.py`: the detector that runs inside PushT RL; it is the earlier version (GRU + rigid T template) that variant C was trained with. See [`ood/README.md`](ood/README.md) (Chinese) |
| `ood/rope/` | Two-arm rope checks AREA, CONN and DRIFT. `judge_server.py`: the online SAM 3 measuring server. `analysis/`: detector, clamp verifier, hold and labelling analysis |
| `ood/vlm/` | Zero-shot Qwen3-VL baseline, and the PushT test set: building, blind labelling and control scripts. The pixel-level baselines are in `ood/rope/analysis/rope_fix/` (`baselines.py`, `novelty*.py`) |
| `ood/viz/` | Diagnostic plots: timelines, ROC, rope rasters and strips, calibration |
| `rl/dice/` | DICE-RL in the world models. `wm_wrapper.py` runs the PushT detector online and ends the episode on an alarm |
| `repro_assets/ood/` | Detector weights: mask VAE, GRUs, rope clamp verifier |
| `paper_rss2027/` | Final report: `main.tex`, `build_pdf.sh`, `main.pdf`; `figs/` and the scripts that draw them in `fig_src/` |

**What is not in this branch**

- The rope RL training code with the verifier gate, the 16-step sustained hold and alarm termination (variants V and VHD in the
  report). It is on the `rope_fix` branch of our separate RL repository (`iws-rl`); `rl/dice/yam_rope/` here is the version before
  those changes.
- World-model and policy checkpoints, SAM 3 weights, robot data and recorded rollouts. Many analysis scripts read them by absolute path
  on our workstation, so they document how each number was made but do not run from a clean clone.

---

# Codebase: IWS + DICE-RL

World models of robot tasks (IWS), DICE-RL policy training inside them, and the code that runs the policies on the real robots.

Models, datasets and results are not in this repository. `bash scripts/link_assets.sh` links the ones the configs read from the
existing checkout on this workstation.

## Layout

| path | what it is |
|---|---|
| `interactive_world_sim/`, `configurations/`, `main.py` | **IWS**: the world model (latent consistency-model dynamics), its datasets and its three-stage training |
| `robotwin_collect/`, `scripts/data_collection/`, `sim/` | data collection: RoboTwin, ALOHA, YAM; `sim/robotwin` and `sim/move_pillbottle_pad` are the simulator sides |
| `env/` | the world model as an environment (`wm_core.py` is the one inference implementation), PushT pose reading, start banks |
| `rl/dice/` | **DICE-RL** in the world models: environments, agents, local controllers, evaluators, configs (`rl/dice/README.md`) |
| `rl/dice/yam_rope/`, `rl/dice/mp/` | the YAM rope and the pill-bottle task: demos -> BC -> RL -> evaluation scripts |
| `rl/reward/` | the Robometer reward server and its client |
| `external/dice-rl`, `external/gym-aloha` | the DICE-RL method and the MuJoCo ALOHA simulator, as plain files |
| `collect/` | keyboard teleop of the world models and demo recording |
| `scripts/data_collection/pusht_{bc,rl}_policy_aloha.py` | **real rollout** of PushT policies on ALOHA (`ROLLOUT.md`, `scripts/data_collection/REAL_ALOHA_ROLLOUT.md`) |
| `interactive_world_sim/real_world/` | robot drivers: ALOHA and `yam/` (YAM arms) |
| `rl/dice/yam_rope/real_handoff/` | the files for running the rope BC on the real YAM arms |

The real PushT runners send absolute targets and refuse a policy that was trained on increments.

## Setup

```bash
source env.sh                     # PYTHONPATH (this repository first), the two pythons, RoboTwin's path
$PY scripts/check_paths.py          # every package must resolve inside this repository
bash scripts/link_assets.sh       # data/, outputs/, output/
$PY -m pytest tests -q
```

`$PY` is the `iws` conda environment (`conda_env.yaml`, `requirements.txt`). That environment has an editable install that points at
another checkout, so always `source env.sh` first (the launchers set the same paths themselves).

## Train a world model

Stage 1 autoencoder, stage 2 dynamics, stage 3 decoder; stage 2 and 3 start from the previous one through `algorithm.load_ae`.

```bash
$PY main.py +name=my_run experiment=exp_latent_dyn algorithm=latent_world_model dataset=real_yam_dataset \
    dataset.dataset_dir=$PWD/data/yam/rope_v2_iws algorithm.action_dim=6 algorithm.training_stage=2 \
    "algorithm.load_ae=<stage-1 ckpt, with = written as \=>" algorithm.sampling_strategy=terminal_only \
    algorithm.noise_scheduler.loss_weighting=uniform dataset.horizon=10 dataset.val_horizon=30 \
    experiment.training.batch_size=8 experiment.training.lr=8e-5
```

## Train a policy with DICE-RL

A run is a task times a seed; the tasks are `easy`, `medium`, `realmedium` (PushT), `bottle`, `bottle_cnn`, `lp` (RoboTwin),
`yam_rope` and `mp` (pill bottle): `rl/dice/cfg/finetune`.

```bash
bash rl/dice/launch/pusht_ctrl.sh 2.5 0 0 real              # PushT: bc weight, GPU, EGL device
bash rl/dice/launch/bottle_ctrl.sh 0 real                   # bottle
bash rl/dice/yam_rope/rm_server.sh start && bash rl/dice/yam_rope/run_rl.sh real
bash rl/dice/mp/rm_server.sh start && bash rl/dice/mp/run_rl.sh real
```

Every launcher takes `smoke` instead of `real` for a 40-step check.

## Credit

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, you must keep the above sentence in `README.md` and the `LICENSE` file to credit the author.
