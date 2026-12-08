# YAM rope: BC, DICE-RL and rollouts in the rope world model

Task: two YAM arms hold a blue rope by its ends and press it into the two black clamps on the table. Everything here runs inside the
rope world model (no robot, no simulator): teleop demos -> BC -> DICE-RL with a Robometer LoRA reward -> rollouts.

The policy's state and action are the 6-d fingertip positions `[x0 y0 z0 x1 y1 z1]` (task frame) in the world model's own action
normaliser. Actions are increments (1.0 = 10 mm per axis), 4-step chunks, 10 Hz. There is no gripper dim and no controller.

## Files

| file | what it is |
|---|---|
| `rl/dice/yam_rope_wm_wrapper.py` | the env `yam-rope-wm-v0` (registered in `rl/dice/register.py`) and `bake_yam_bank` |
| `rl/dice/cfg/finetune/domain/yam.yaml`, `task/yam_rope.yaml` | the RL config (reward settings live in the task file) |
| `rl/dice/cfg/pretrain/yam_rope_bc20_top/` | the BC config |
| `collect/teleop_yam_wm.py`, `collect/run_teleop_yam.sh` | keyboard teleop of the world model |
| `collect/record_yam_bc.py`, `collect/run_record_yam_bc.sh` | record the BC demos (one per start) |
| `paths.py`, `paths.sh` | where every input / output is (environment variables with defaults) |
| `starts_top20.json`, `starts_eval25.json` | the 20 demo starts (rope above both clamps) and the 25 evaluation starts (those 20 + `u0`-`u4`) |
| `convert_bc.py`, `train_bc.sh`, `rollout_bc.py` | demos -> increment dataset, BC training, BC rollout in the world model |
| `bake_banks.py` | the start banks `train20` / `eval25` |
| `rm_server.sh` | the reward server (rope Robometer LoRA) |
| `relabel.py`, `run_rl.sh` | the demos relabelled with the RL's reward, the RL launcher |
| `eval_rl.py`, `score.py`, `eval_watch.sh` | rollouts of a checkpoint to the cap, their scoring, the watcher that does both for every checkpoint |
| `rollout_stop.py`, `videos.py` | videos: rollouts that end on success (as in training) / an evaluated rollout annotated with the reward |

## What is not in git

`outputs/` and `data/` are not tracked. `paths.sh` / `paths.py` give each file's variable and default place.

| variable | what | size | needed for |
|---|---|---|---|
| `ROPE_WM_CKPT`, `ROPE_WM_CFG` | the world model (dynamics stage 2 40k + decoder stage 3 20k, one checkpoint) and its STAGE-2 config (horizon 10) | 366 MB | everything |
| `ROPE_DATA` | the world model's dataset `rope_v2_iws`: the starts are the first 9 real frames of its episodes | 1.3 GB | teleop, recording, banks, BC rollout |
| `ROPE_DEMOS` | the 20 teleop demos | 80 MB | BC dataset |
| `ROPE_BC_DIR` | BC dataset, BC runs (`runs/<run>/checkpoint/state_<epoch>.pt`, `.hydra/`, `delta_meta.json`) | 111 MB per checkpoint | RL, BC rollout |
| `ROPE_RL_DIR` | banks, relabelled dataset, RL runs, evaluations, logs | | RL |
| `ROPE_RM_CKPT` | the rope Robometer LoRA, merged checkpoint | 8.8 GB | reward server |
| `ROBOMETER_DIR`, `ROBOMETER_PY` | the Robometer code tree and its python | | reward server |
| `PY` | the iws python | | every script |

The world model's first load fetches the I3D weights (`i3d_torchscript.pt`, 51 MB) if they are not in
`interactive_world_sim/algorithms/common/metrics/`.

## Steps

Run from the repository root. Each step's output is the next one's input; the defaults chain them.

```bash
Y=rl/dice/yam_rope; source $Y/paths.sh

# 0. look at the world model
bash collect/run_teleop_yam.sh

# 1. demos: 20 starts, one demo each -> $ROPE_DEMOS
bash collect/run_record_yam_bc.sh

# 2. BC: increment dataset (1.0 = 10 mm), 3000 epochs, a checkpoint every 500
$PY $Y/convert_bc.py --out $ROPE_BC_DIR/data/yam_rope_bc20_top_d10 --pos_mm 10
bash $Y/train_bc.sh                                   # -> $ROPE_BC_DIR/runs/<date>_<time>_42

# 3. BC rollout: 25 starts, 180 steps -> $ROPE_BC_DIR/rollout_s2000 (rollout.npz, grid.mp4, sheet.png)
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 $PY $Y/rollout_bc.py --ckpt $ROPE_BC_DIR/runs/<run>/checkpoint/state_2000.pt --tag s2000

# 4. RL inputs: reward server, start banks, the demos relabelled with the RL's reward
bash $Y/rm_server.sh start
$PY $Y/bake_banks.py                                  # -> $ROPE_RL_DIR/banks/{train20,eval25}
$PY $Y/relabel.py --src $ROPE_BC_DIR/data/yam_rope_bc20_top_d10 --out $ROPE_RL_DIR/data/yam_rope_bc20_rm090_d10

# 5. RL: 30000 steps, a checkpoint every 2000 -> $ROPE_RL_DIR/rl/yam_rope_rm_incr-finetune/<run>
ROPE_BC_RUN=$ROPE_BC_DIR/runs/<run> bash $Y/run_rl.sh smoke        # 40 steps, 4 envs
ROPE_BC_RUN=$ROPE_BC_DIR/runs/<run> bash $Y/run_rl.sh real

# 6. evaluation of every checkpoint: 25 starts x seeds 0, 1, run to the cap -> $ROPE_RL_DIR/eval/<run>/
bash $Y/eval_watch.sh $ROPE_RL_DIR/rl/yam_rope_rm_incr-finetune/<run> <trainer pid>
#    one checkpoint by hand (--strategy base = the frozen BC inside the checkpoint):
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 $PY $Y/eval_rl.py --ckpt <run>/model_step_2000.pth --out X.npz [--strategy base]
$PY $Y/score.py X.npz

# 7. videos
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 $PY $Y/rollout_stop.py --ckpt <run>/model_step_2000.pth --out DIR --tag "step 2000"   # ends on success
$PY $Y/videos.py X.npz DIR "step 2000"                                                                                  # an evaluated rollout
```

A checkpoint trained on another machine carries that machine's paths: give `eval_rl.py` / `rollout_stop.py` `--wm_ckpt`, `--run_cfg`
(and `--socket`).

## How a rollout is judged

- The reward server reads the last 8 frames every 4 steps: a progress value P and a success value S. In training, S >= 0.90 ends the
  episode (`task/yam_rope.yaml`).
- `eval_rl.py` runs every episode to the cap (200) and `score.py` reads it afterwards: whether and when S first reached 0.90, S at the
  end, and an independent rope-height rule on the last frame (the rope beside each clamp at the slot height).
- The success head can be fooled (a rope arched above the clamps, a gripper hiding a clamp): look at the videos before trusting a count.
