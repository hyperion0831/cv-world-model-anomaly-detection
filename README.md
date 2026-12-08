# IWS + DICE-RL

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
