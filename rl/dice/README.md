# `rl/dice` — DICE-RL integration

=== REFERENCE === `external/dice-rl` (real-stanford/dice-rl, *From Prior to Pro: Efficient
Skill Mastery via Distribution Contractive RL Finetuning*, ICML 2026, arXiv 2603.10263)

**`external/dice-rl` is read-only. Nothing here edits it.** The method is theirs; only the
task is ours.

## How that is possible

Their launcher is a thin hydra shell, and their registry is a plain dict:

```
script/run.py                      cls = hydra.utils.get_class(cfg._target_); cls(cfg).run()
script/run.py:36                   config_path "possibly overwritten by --config-path"
env/gym_utils/wrapper/__init__.py  wrapper_dict = {...}   module-level, mutable
env/gym_utils/__init__.py:86       env_type "pusht" looks wrappers up by name in it
```

So three additive moves suffice:

1. our own `cfg/`, passed with `--config-path`
2. `_target_` → a subclass of theirs in `agents.py`
3. that subclass imports `register.py`, whose import side effect inserts our wrapper into
   their `wrapper_dict` — always before `PreTrainAgent.__init__` reaches `make_async`

## Files

| | |
|---|---|
| `delta_action.py` | (ADDED 2026-11-19) the policy's ONLY action interface: increments of the pose the env reports; the conversion to the absolute command, `delta_meta.json`, the records of what a BC / RL run was trained with, the dataset migration |
| `convert.py` | 96 collected episodes → `train.npz` (actions = increments, `--norm_step`) + `normalization.npz` + `delta_meta.json` |
| `wrapper.py` | the MuJoCo task in their `{state, rgb}` format — modelled on `env/gym_utils/wrapper/pusht_image.py` |
| `register.py` | the `wrapper_dict` injection |
| `agents.py` | `_target_` entry points, no behaviour of their own |
| `wm_env.py` | `WMEnvBase`: the world-model env's shared skeleton for both domains (gym surface, step/reset, batching hooks, foundation reward, start-bank reset); `env/wm_core.py` is the ONE IWS inference implementation behind it (`WMSpec` records each model's load-time overrides) |
| `wm_wrapper.py` / `robotwin_wm_wrapper.py` | the PushT / RoboTwin world-model envs: thin `WMEnvBase` subclasses (sanitise, reset bookkeeping, estimator + reward wiring); RoboTwin `reward_source: none \| foundation \| estimator`; PushT `policy_normalizer` (CHANGED 2026-11-12) = the policy's affine when it is not the model's own (the real model `outputs/pusht_real`: `repro_assets/pusht_real_action_normalizer.json`), converted at the dream |
| `pusht_estimator.py` / `pusht_reward.py` | PushT: the CV labeler over the decoded frame; `compute_reward` + the box criterion + the info keys |
| `robotwin_estimator.py` / `robotwin_reward.py` | RoboTwin: the bottle-pose regressor; `score_frame` / gate / per-episode log, the expert-dataset reward builder (`python -m rl.dice.robotwin_reward`) and the evaluation records |
| `wm_batch.py` / `wm_rollout.py` | cross-env batching of the world-model calls -- the only venv path for both WM ids; `LockstepRunner` = the same barrier for the evaluators' lock-step rollouts |
| `../../scripts/data_collection/pusht_rl_policy_aloha.py` | the real-ALOHA rollout of a DICE-RL policy trained in the real world model `outputs/pusht_real` (units = the checkpoint's `policy_normalizer`). CHANGED (2026-11-12): replaces `scripts/inference/aloha/pusht_policy_aloha.py`, the deleted camera-1 model's deployment (removed with `tests/rl/test_real_deploy.py`) |
| `cfg/finetune/ft.yaml` + `domain/{pusht,robotwin,robotwin_bim8,yam,mp}` + `task/{easy,medium,realmedium,bottle,bottle_cnn,lp,yam_rope,mp}` | the ONE finetune cfg: recipe = task (which names its domain) x seed; `task=bottle` is RoboTwin adjust_bottle |
| `cfg/pretrain/iws_pusht_{centre1,rot180tele}/pre_flow_matching_mlp_img.yaml` | the tasks' BC configs, copied from their pusht config with every changed line marked `CHANGED` (the 2026-08 task families were deleted 2026-09-27; CHANGED 2026-11-12: `iws_pusht_real_centre1` deleted with the camera-1 model) |

## The one change outside this package

**`env/__init__.py` was deleted.** Both repos have a top-level `env` package. Ours had an
`__init__.py`, so it was a regular package and shadowed theirs entirely — `import
env.gym_utils` raised `ModuleNotFoundError`. Theirs has no `__init__.py`, i.e. it is already
a namespace package.

Deleting ours makes both namespace packages, and Python merges them across `sys.path`:

```
env.__path__ = [<this repository>/env, .../external/dice-rl/env]
env.cv_labeler        -> ours
env.gym_utils.wrapper -> theirs
```

Safe because the two trees share no module name (ours: `cv_labeler expert_action
fast_executor mj_warmup pusht_assets pusht_wm_env reach_clip reset_sets sim_expert sim_pusht_executor start_bank state_viz
wm_core world_model`; theirs: `furniture-bench gym_utils plot_traj pusht`) and nothing
used the deleted file's one re-export — every import in the repo is `from env.<module>
import ...`, which namespace packages serve. 42 tests pass unchanged.

## The policy acts in increments -- the only action interface (CHANGED 2026-11-19)

User 11-19: "改成增量吧", "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量", "请保证对于IWS和robotwin mujoco来说输入其实是不变的，
变化的只是组成的形式". `delta_action.py` (module text there) is the whole mechanism:

```
what the BC / RL policy outputs      a = a_BC + residual              increments, clipped to [-1, 1] at the env
what the env builds from it          target = state + scale * clip(a) on the pose dims; the grippers stay absolute
what the simulator / world model gets the ABSOLUTE command `target`    same units, same code path as before (step_abs)
```

* `scale` = how far 1.0 moves in one step = the boundary of a step. A per-dataset choice with no default, stated when the
  dataset is made and recorded in `<dataset>/delta_meta.json`; `env.specific.delta_action` names that file.
* The input of the simulators and of the world model is unchanged: `step()` only composes the absolute command and hands
  it to `step_abs()`, the code that ran before. `step_abs()` is also the entry of everything that holds an absolute
  command of its own (the teleop recorders, scripted checks). An env built without `delta_action` resets and refuses `step()`.
* Datasets: the converters turn the recorded absolute targets into increments of each row's own state and write
  `delta_meta.json`; `python -m rl.dice.delta_action --src ... --out ...` migrates a dataset converted before 2026-11-19.
* The record of what a policy was trained with: a BC run writes `<run>/delta_meta.json`; a finetune run checks that its
  expert data and its frozen BC carry the same numbers and writes them into the cfg its checkpoints save. Evaluators read
  those records; a checkpoint without one was trained on absolute targets and is refused.
* Not wired: the RoboTwin ee8 world-model env (`robotwin_wm_wrapper.py`, 8-d quaternion action) -- its `step()` refuses,
  `step_abs()` works; and the real-robot runners (`scripts/data_collection/pusht_{bc,rl}_policy_aloha.py`) still execute
  absolute targets and refuse an increment policy.

## Two data decisions that are not cosmetic

**Actions and states are passed through, and `normalization.npz` records the identity.**
Their `process_pusht_dataset.py` refits min/max over whatever dataset it is given. Doing that
here would refit over our 66 episodes and produce a narrower box than the world-model
checkpoint's affine, which was fitted over all 10k demonstrations — the same physical pusher
target would then carry different numbers in the two coordinate systems, and phase 5
finetunes this policy against that world model.

**`state` is the achieved end-effector (4-d), not the commanded one.** Their image config
uses `obs_dim: 2`, "Only agent position for image-based"; the direct analogue is the two
arms' achieved xy. Conditioning a policy on its own command would condition it on something
it never observed.

The goal is **not** in the observation: task1 has one fixed goal, so it is a constant. That
is the single line to change when one policy has to cover task1–6.

## Success is the box criterion (pos <= 4 px AND ang <= 6 deg); MPD is retired

CHANGED (2026-09-14, user: "以后全部使用box"): success = some step of the episode at which the CV
pose's position error is <= 4 px AND its angle error is <= 6 deg simultaneously
(`env/pusht_assets.py` BOX_POS_TOL / BOX_ANG_TOL / `box_dist`); the episode ends at that step.
One definition is shared by the wrappers, the converters and every evaluator (`evaluate.py`,
`evaluate_wm.py`, `evaluate_residual.py`). MPD (max point displacement, <= 5 px) was the 2026-08
criterion; it is no longer computed, reported or stored anywhere. Tables below that say "MPD"
are from that era and are kept as history, not as the current measure.

## The collector records the observation AFTER the action (off-by-one)

`convert.py` must shift observations forward by one. Proven by replaying a demonstration's
actions from the same reset state and asking which dataset index the env reproduces:

```
env after k actions vs dataset[t], mean error px      images, mean |diff| levels
        t=0    t=1    t=2                                     t=0     t=1     t=2
 k=1   0.00   4.00   6.87                              k=1   0.195  10.287  16.825
 k=2   4.00   0.00   2.87                              k=2  10.334   0.213  11.602
```

The zeros sit one step off the diagonal: `states[t]` and `images[t]` are the state **after**
`actions[t]`. Pairing them directly asks the policy to predict the action it has already
executed — and since the achieved pose equals the command to within **0.15–0.84 px**, the
label is readable straight off the input. The identity map scores near-zero loss; the policy
learns nothing about what to do next, and in closed loop it outputs "stay where you are".

The fix keeps all T actions and shifts the observations, supplying `reset_observation()` for
t = 0 — the one observation the collector never stored, and the one every evaluation episode
begins from. All 66 episodes share it because they share a start pose.

`--no_shift` reproduces the broken pairing for diagnosis. The regression check (the former
`rl/dice/diagnose.py` CHECK 1, deleted 2026-09-27 with the fixed-start task family it was
hardwired to): dataset first frame vs env reset frame must agree to the render noise floor
(~0.2 levels), not 10.6.

## The image observation space must be declared `float32`, and it is a lie

`spaces.Box(0, 255, ..., dtype=np.uint8)` is the honest declaration for what `_rgb()`
returns, and it makes `venv.reset()` come back **all NaN, with no error anywhere**.

`AsyncVectorEnv` sizes its shared buffer from `dummy_env_fn`, which builds every rgb key
from `shape_meta` as `float32` (`env/gym_utils/__init__.py:268-281`) — 196608 bytes per env.
The worker writes with **its own** `env.observation_space`
(`async_vector_env.py:777`) — 49152 bytes per env if that says uint8. Four workers then fill
only the first quarter of the buffer, env 0 reads those bytes back as `float32`, and the
pixels of all four envs reinterpreted as floats are NaN.

Theirs survives this because `robomimic_image.py` declares `float32` / `(0,1)` at :120-131
and returns `astype(np.uint8)` in 0..255 at :166. The **declaration** is load-bearing; the
**bounds** are not — nothing checks them, and the vision net does its own `/255`
(`vision_resnet_mlp_flow_matching.py:278`), so 0..255 is the value range both the env and
the dataset must produce. We copy that shape exactly, including the contradiction.

Related hazard, not currently active: rgb is **HWC** on the env side (from `shape_meta`) and
**CHW** on the dataset side (`agent/dataset/sequence.py`). Byte counts match, so getting it
wrong also produces no error — only a scrambled image and a policy that never learns.

## Verified

| | |
|---|---|
| their `StitchedSequenceDataset` loads our `train.npz` unmodified | 66 trajectories, 3102 samples, `actions (4,4)`, `cond[state] (1,4)`, `cond[rgb] (1,3,128,128)` uint8 |
| `register.py` injects into their live `wrapper_dict` | ✓ |
| wrapper constructs / resets / steps | start reward −1.3204 matches the collection's `start_reward` exactly |
| **venv image == direct image, bit for bit** | both sides under `MUJOCO_GL=osmesa`: `max diff 0`, `0 / 49152` pixels differ, per-channel means `[241.74 224.90 156.84]` both |
| venv `reset` / `step` through `AsyncVectorEnv(n=4)` | `rgb (4,1,128,128,3) float32` all finite; `state (4,1,4) float32`; 4-step reward −5.3606 ≈ 4 × −1.3204; mean frame change 18.6 levels |
| `env/` namespace merge | both trees importable, no name collision |
| repo regression | 42 tests pass |

## Usage

```bash
python -m rl.dice.convert \
  --runs outputs/diagnostics/squeeze_task_20260924/demos/rot180_teleop \
  --out data/dice/rot180tele_goalvis --draw_goal --norm_step <boundary of one step, normalised units>   # CHANGED (2026-11-19)

export IWS_DICE_DATA_DIR=$PWD/data/dice/rot180tele_goalvis     # the task's converted demos
export DPPO_LOG_DIR=$PWD/outputs/dice
# CHANGED (2026-09-27, code review M6): cap the BLAS/OpenMP threads -- without it every process on
# robo01 spawned ~400 threads; the numbers do not depend on it (the compute is on the GPU)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# their invocation form: --config-dir is the LEAF directory, --config-name the file name
# MUJOCO_GL=osmesa, not egl: `asynchronous=True` is hardcoded in their make_async, and a
# forked worker cannot allocate an EGL context (EGL_BAD_ALLOC).
cd external/dice-rl && MUJOCO_GL=osmesa PYTHONPATH=$OLDPWD python script/run.py \
  --config-dir=$OLDPWD/rl/dice/cfg/pretrain/iws_pusht_rot180tele \
  --config-name=pre_flow_matching_mlp_img
```

## Evaluate with `model`, never `ema`

`ema` scores **0.00** where `model` scores **0.75** on the same checkpoint. Not a subtlety —
the EMA weights are unusable here, and their own eval loop agrees (`policy = self.model`,
`train_flow_matching_img_agent.py:108`).

The cause is a units mismatch in their config, not a bug: `ema.max_value: 0.9999` with
`train.update_ema_freq: 10` gives one EMA update per 10 epochs, i.e. 2000 updates across the
whole 20000-epoch run, while a 0.9999 decay needs ~10^4 updates to forget its initialisation.
The EMA never catches up. Anything diagnosed on EMA weights is an artifact of that: they look
like a policy that ignores the image and freezes in place, and none of it holds for `model`.

## Measured results (task1, 2026-08, HISTORICAL: under the retired MPD <= 5 px criterion; 16 episodes per point)

| epoch | 1000 | 2000 | 4000 | 6000 | 8000 | 10000 | 12000 | 14000 | 16000 | 18000 | 20000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| success | 0.62 | 0.94 | 0.75 | 0.94 | 0.75 | 0.75 | 0.88 | 0.69 | 0.62 | 0.75 | 0.75 |
| MPD med | 4.80 | 4.35 | 4.34 | 4.36 | 4.39 | 4.43 | 4.29 | 4.78 | 4.83 | 4.70 | 4.67 |

Individual success rates are within ~2 SE of each other (n=16, SE ~= 0.11) and should not be
ranked — ep2000's 0.94 here fell to 0.688 at n=32. Re-measured at n=32 and pooled with the
n=16 draws (same config, independent episodes):

| checkpoint | pooled | 95% CI (Wilson) | MPD median |
|---|---|---|---|
| **state_6000.pt** | **43/48 = 0.896** | **0.778 – 0.955** | 4.46 |
| state_12000.pt | 41/48 = 0.854 | 0.728 – 0.928 | 4.54 |
| state_2000.pt | 37/48 = 0.771 | 0.635 – 0.867 | 4.63 |

**Recommended: `state_6000.pt`, `model` weights, act_steps 4, flow_steps 10.** Copied with a
manifest to `outputs/dice/bc_best/`. 6000 and 12000 are not separable; 2000 is worse.

The MPD median is unthresholded and steadier, and it separates the run cleanly:
**4.29-4.43 for epochs 2000-12000 against 4.67-4.83 for 14000-20000**. Later checkpoints are
worse — their Fig 4 argument, reproduced on our own criterion.

Reference points. Every episode starts at MPD 58.55. Replaying a demonstration's recorded
actions through the eval env reaches 1.76-4.79 px, which is what validates the harness.

Compare the policy against the **66 episodes it was trained on**, not the 96 collected: the
66 are the ones filtered to MPD <= 5 px, so their 5 px rate is 1.000 by construction and the
96-episode yield (0.688) describes the collector, not the training signal.

| MPD threshold | policy ep6000 (n=48) | 66 training demos |
|---|---|---|
| 3 px | 0.104 | 0.561 |
| 4 px | 0.250 | 0.879 |
| 5 px | 0.896 | 1.000 |

The policy is worse at every threshold, and the gap widens as the threshold tightens. Because
the 66 are a success-filtered set, the honest statement is the threshold-free one: the
training demonstrations sit at **MPD mean 2.79 / median 2.72, terminal position error 1.56 px,
angle 3.78 deg**, while the policy sits at **MPD median 4.42**. It reproduces the behaviour
and loses roughly 1.7 px of terminal precision.

Note the angle figure is barely above the CV labeler's own noise (p50 1.79 deg, p95 5.26 deg),
so angle is not a trustworthy optimisation target at this scale; position is.

Levers tested and closed:

| lever | result |
|---|---|
| `act_steps` 4 vs 2 | no difference (0.75 / 0.75), MPD 4.40 vs 4.82 — keep 4 |
| `flow_steps` 10 vs 20 at inference | worse on both checkpoints, MPD +0.41 / +0.42 — keep 10 |

The policy's MPD distribution sits *on* the 5 px threshold, which is why the success rate is
volatile while the median barely moves. Raising the success rate means shifting that
distribution, not training longer.

## Not built yet

- a RoboTwin BC-checkpoint evaluator in the world model (`evaluate_wm.py` is PushT-only; RoboTwin BC
  ckpts were scored by the research directory's `wm_eval.py`). Residual checkpoints of both domains go
  through `evaluate_residual.py --env wm`.
- a RoboTwin workspace box: `robotwin_wm_wrapper._sanitise` clips to [-1, 1] and renormalises the
  quaternion only; the PushT reach clip is registered per action affine (`env/reach_clip.py`) and the
  ee8 affine is not registered.
