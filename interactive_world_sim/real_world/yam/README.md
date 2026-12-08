# Bimanual YAM: collection and calibration

Rig: two standard I2RT YAM followers (linear_4310 gripper) teleoperated by two YAM leaders with
teaching handles, one D435i scene camera and a D405 on each wrist. The wiring (CAN names,
camera serials, arm types) is in `rig.py`; the CAN names come from the udev rule
`/etc/udev/rules.d/90-can.rules` on the collection desktop.

## Environment

Python 3.11 venv with i2rt (upstream, editable) next to this repo:

```bash
uv venv --python 3.11 ../.venv-yam
VIRTUAL_ENV=../.venv-yam uv pip install -e ../i2rt pyrealsense2 opencv-contrib-python h5py pynput scipy atomics
echo "$PWD" > ../.venv-yam/lib/python3.11/site-packages/iws_rl_path.pth   # import interactive_world_sim
```

## Session checklist

1. Power on all four arms, then `python scripts/data_collection/yam_check.py` (moves nothing):
   every interface UP, leaders answer on motors 1-6, followers on 1-7, three cameras on USB3.
   `--view` shows the cameras labelled with their configured role (check that `wrist_right`
   really is the right wrist).
2. Calibrate if the cameras or arm bases moved (see below), then
   `python scripts/calibration/calibrate_yam.py verify`.
3. Collect:
   ```bash
   python scripts/data_collection/collect_real_yam.py -o data/yam/rope_routing_play --operator <name>
   ```
   `--swap_leaders` crosses the teleop (left handle drives the right follower and vice versa).
   Data stays keyed by the follower side; the file attrs record `swap_leaders` and
   `leader_channels`. Pose each handle like the follower it drives before pressing `e`.

| key | action |
|---|---|
| `e` | engage teleop (followers sync slowly to the leaders) / disengage |
| `c` | start recording (needs synced teleop) |
| `s` | stop and save |
| `SPACE` | **e-stop**: followers compliant, current episode deleted, latched until `r` |
| `r` `r` | reboot arms: park at rest, release, reconnect. **Hold both followers** before the second `r` (hands off the leaders) |
| `BACKSPACE` x2 | delete the last saved episode |
| `q` `q` | quit (parks the arms). **Hold both followers** before the second `q` |
| `g` | lock / unlock both follower grippers closed (cannot unlock while recording) |
| `n` / `p` | next / previous collection condition (with `--per_condition`) |
| `f` | toggle the live window fullscreen (`--fullscreen` starts that way) |

Episodes auto-save after `--total_steps` (200 = 20 s at 10 Hz). Motor errors, CAN loss and a
follower that cannot track its command (collision / jam) trigger the e-stop automatically.
`session_log.jsonl` in the output directory records every save / discard / e-stop / reboot.

Size: ~2.8 MB per step with three 640x480 RGB cameras (uncompressed, as ALOHA), i.e.
~0.55 GB per 200-step episode and ~330 GB for 200 minutes. The collector refuses to start an
episode when less than `--min_free_gb` (30) would remain.

## Rope collection v2: end-effector teleop (`--ctrl ee`)

Follows Yixuan's ALOHA `bimanual_rope` collection (`utils/action_utils.py`,
`aloha_bimanual_puppet.py`), adapted to YAM. Settings live in `rig.EEControl`.

```bash
python scripts/data_collection/collect_real_yam.py -o data/yam/rope_v2 --ctrl ee \
    --per_condition 25 --swap_leaders
```

- **Control:** each follower tracks only the xyz of its handle's grasp_site. The handle joints
  go through the follower FK, then the clip box, a 50 ms low-pass and an **10 cm/s speed limit**
  (at most 10 mm per 10 Hz step). A faster handle is not an error: the follower lags behind and
  catches up once the handle slows down. IK at a **fixed gripper orientation** turns the target back
  into follower joints: the two grippers point at each other (approach axis turned 90 deg inward,
  60 deg below horizontal) and the fingers close front / back, so the rope runs left / right
  between the hands as on ALOHA, where the arms face each other (ALOHA tilts 15 deg; 60 is what
  reaches the whole box on YAM). All of this runs in each arm's own base frame, so
  the control loop does not use the hand-eye calibration.
- **Handle mapping:** relative. Where each handle is when `e` is pressed becomes the centre of
  its follower's box, and the follower copies the handle's displacement from there
  (`EEControl.handle_relative`). Hold the handles where it is comfortable, then press `e`; to
  re-centre, press `e` twice (disengage, engage).
- **Clip box:** one box, mirrored between the arms in the task frame, so both arms' actions
  have the same per-axis range:
  - Task frame: origin midway between the bases on the table surface, x forward, y toward the
    right arm, z up (height above the table).
  - Right arm: x 0.12 to 0.40, y 0.02 to 0.22, z 0.012 to 0.10 m.
  - Left arm: y -0.22 to -0.02, other axes the same.
  - Sized for the rope (47.7 cm): the outer edges are 44 cm apart, so the rope is taut when both
    grippers sit on their outer walls. The grasp point stays inside the scene image everywhere;
    the fingers and housing leave it near the outer walls. The inner edges keep the two grippers
    at least 2.5 cm apart.
  - z is the fingertip centre above the table. The two bases stand at different heights (the
    right one ~3.8 cm higher), so each arm converts with its own measured table height
    (`EEControl.table_z_local`). Re-measure it if an arm base is moved.
  - Tightest spot: the near, outer, high corner, where the gripper passes about 2 cm from its
    own base / shoulder (model without the wrist camera and cables).
  - Every point of both boxes was checked reachable at the fixed orientation.
  - The scene view draws the boxes (red = right arm, blue = left arm) and the commanded
    points. The status bar shows `R:CLIP x+` when a handle is outside its box.
- **Gripper:** grasp the rope with the triggers, then press `g`. Both follower grippers stay
  closed, and recording refuses to start without the lock.
- **Conditions:** 12 = 3 rope layouts (top / middle / bottom) x 4 gripper modes
  (in-in, in-out, out-in, out-out, given as right-left).
  - The status bar shows the current condition and its count.
  - When a condition reaches `--per_condition`, the collector moves on to the next unfinished one.
  - `n` / `p` switch conditions by hand.
  - Counts resume from the episodes already in `-o`.
- **Clamp check:** at every episode start the clamps are located in the scene camera by matching
  templates from `calib/scene_reference.png`, using `rig.clamp_ref_boxes`. Their task-frame
  positions and their drift since the session's first episode are stored per episode, with a
  warning above 5 mm.
- **Recorded:**
  - `action` (T, 6): the commanded xyz of [right, left] in the task frame.
  - `joint_action` (T, 14): the raw handle joints.
  - `obs/ee_leader_task` (T, 6): handle targets before the clip (handle + offset).
  - `obs/ee_handle_offset` (T, 6): the offset fixed at engage, in each arm's base frame.
  - `obs/ee_actual_task` (T, 6): the follower FK.
  - `obs/ik_err` (T, 2).
  - Everything from the joint mode.
  - Per-episode attributes: `condition`, `rope_layout`, `gripper_mode`,
    `clamp_check`, `clamp_drift_mm`.
  - Root attributes: `ctrl_mode`, `world_T_task` (through the left base) and `ee_box_task`.

## Data format

ALOHA layout (`episode_<id>.hdf5`), see the docstring of `episode_writer.py`. The 14-dim
vectors are `[right(6 joints + gripper), left(...)]`; gripper is normalized, 0 = closed.
`action` is the leader command; `obs/joint_pos` the follower. `obs/ee_pos` and
`obs/full_joint_pos` follow the ALOHA definitions; `world_t_robot_base`, camera intrinsics and
`cam_T_world` extrinsics come from the calibration (identity and `calibrated=False` without one).

## Calibration

The ChArUco board (12 x 9 squares of 30 mm, DICT_5X5_250) lying on the table is the world
frame. Do not move it until all stages are done.

The board is 6 mm thick. The world frame is the board's top surface with +z pointing **down**
into the table (OpenCV board convention), so the table surface is at world z = +0.006 m. This is
stored as `table` in `calib/calibration.json` and as `board_thickness_m` in `RigConfig`.

```bash
python scripts/calibration/calibrate_yam.py scene                 # scene camera -> world_T_cam
python scripts/calibration/calibrate_yam.py handeye --side right  # 12+ wrist views -> world_T_base, ee_T_cam
python scripts/calibration/calibrate_yam.py handeye --side left
python scripts/calibration/calibrate_yam.py verify                # FK drawn into the scene camera
```

Results go to `calib/calibration.json` (+ the raw hand-eye samples). Re-run `scene` whenever the
scene camera is re-aimed. `tests/real_world/test_yam_geometry.py` checks the solver conventions
on synthetic data.

## Training an IWS world model on a collection

For end-effector-control collections (`--ctrl ee`, rope v2). `RealAlohaDataset` cannot read YAM
episodes: it recomputes the action from `obs/joint_pos` with the ViperX kinematics and names its
cache after `camera_1_color`. YAM data goes through its own dataset, `dataset=real_yam_dataset`
(`datasets/latent_dynamics/real_yam_dataset.py`), which reads a cache built once per collection.

### 1. Build the dataset

```bash
python scripts/data_collection/build_yam_iws_dataset.py -i data/rope/rope_v2_scene -o data/yam/rope_v2_iws
```

`-i` is a collection directory (the collector's output or its scene-only export), a directory of
`.zip` parts of one (as Google Drive downloads a shared folder), or one `.zip`; zips are read in
place. Rope v2 first half (300 episodes, 31 GB) takes 70 s with 6 workers and gives 1.3 GB:
train 276 episodes / 55,200 steps, val 24 / 4,800.

| output | content |
|---|---|
| `<out>/{train,val}/cache.zarr` | 128 x 128 frames (JPEG 2000, 47 dB) + the action; opened in place, no RAM copy |
| `<out>/{train,val}/cache.zarr.zip` | the same arrays in one file, for copying to another machine (`--no_zip` to skip) |
| `<out>/manifest.json` | split, condition and source of every episode, the task frame, the calibration, the checks |

- **Image:** the static scene camera (`camera_0_color`), the whole 640 x 480 frame resized to
  128 x 128 (`--crop full`, so the picture is squeezed horizontally). The clip boxes span most of
  the frame's width, which a centre square (`--crop center`) would cut.
- **Action (6 numbers):** where the two fingertips actually were: `obs/ee_actual_task` =
  [right x, y, z, left x, y, z] in metres, in the task frame (origin midway between the bases on
  the table, x forward, y toward the right arm, z up). It is the forward kinematics of the
  measured follower joints.
  - The teleop commands (`action`, `joint_action`, `obs/ee_leader_task`, `obs/follower_cmd`) are
    never read. On rope v2 the commanded point is 17 / 9 mm (median, right / left) away from the
    reached one, largely a constant offset (the fingertip hangs 9 / 5 mm below its target).
  - The reached range is wider than the clip box: z goes down to 0 (the box floor is 1.2 cm).
    `manifest.json` has the reached range (`action.reached_range_all_episodes`).
- **Checks, every step of every episode;** a file that fails stops the build:
  - the stored xyz is the forward kinematics of the measured joints (it must equal `obs/ee_pose`
    seen from the arm's base, shifted into the task frame);
  - the grippers stay closed (measured opening at most 0.05);
  - the gripper orientation stays within 15 deg of the recorded fixed one (rope v2: at most 9.2).

  The last two are why the two positions are the whole action. A joint-mode recording (free
  6-DoF handles) has no `obs/ee_actual_task` and is rejected.
- **Split:** each condition is one continuous run cut every 200 steps, so neighbouring episodes
  are 0.1 s apart. Held out are the last `--val_per_run` (2) episodes of every run of consecutive
  episodes with one condition: 12 x 2 = 24 episodes, every condition is validated, and each
  held-out block touches the training data on one side only.

### 2. Train

`dataset=real_yam_dataset algorithm.action_dim=6`; the yaml already has the action layout.
Samples per optimizer step = devices x `batch_size` x `accumulate_grad_batches`. A later stage
loads the previous one through `algorithm.load_ae`, which needs the checkpoint inside its run
directory (`<run>/checkpoints/<ckpt>` next to `<run>/.hydra`). One epoch of rope v2 (first half)
is 55,200 frames in stages 1 and 3 and 54,924 ten-step windows in stage 2.

```bash
D=data/yam/rope_v2_iws
COMMON="experiment=exp_latent_dyn dataset=real_yam_dataset algorithm=latent_world_model \
  dataset.dataset_dir=$D algorithm.action_dim=6 experiment.validation.batch_size=1 \
  wandb.entity=local wandb.mode=disabled"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # load_ae reads a full checkpoint (torch >= 2.6)

# stage 1, autoencoder on single frames: 32 samples per step, lr 8e-5 (the yaml default)
python main.py +name=yam_rope_ae $COMMON algorithm.training_stage=1 \
  dataset.horizon=1 dataset.pad_before=0 dataset.pad_after=0 dataset.val_horizon=10 \
  experiment.num_devices=4 experiment.training.batch_size=8 experiment.training.max_steps=<steps>

# stage 2, dynamics on the frozen encoder: 64 samples per step, lr 8e-5 (as the rope v2 run)
python main.py +name=yam_rope_dyn $COMMON algorithm.training_stage=2 \
  algorithm.sampling_strategy=terminal_only algorithm.noise_scheduler.loss_weighting=uniform \
  'algorithm.load_ae=<stage-1 run>/checkpoints/<ckpt>' dataset.horizon=10 dataset.val_horizon=30 \
  experiment.num_devices=2 experiment.training.batch_size=16 \
  experiment.training.optim.accumulate_grad_batches=2 experiment.training.lr=8e-5 \
  experiment.training.max_steps=<steps>

# stage 3, decoder on the frozen encoder + dynamics: 16 samples per step, lr 8e-5 (decoder 8e-6)
python main.py +name=yam_rope_dec $COMMON algorithm.training_stage=3 \
  algorithm.sampling_strategy=terminal_only algorithm.noise_scheduler.loss_weighting=uniform \
  'algorithm.load_ae=<stage-2 run>/checkpoints/<ckpt>' \
  dataset.horizon=1 dataset.pad_before=0 dataset.pad_after=0 dataset.val_horizon=10 \
  experiment.num_devices=2 experiment.training.batch_size=8 experiment.training.lr=8e-5 \
  experiment.training.max_steps=<steps>
```

An `=` inside a checkpoint name has to be escaped for hydra (`epoch\=0-step\=50000.ckpt`).
`tests/real_world/test_yam_iws_data.py` runs the builder and the dataset on synthetic episodes.

### Not covered yet

- The IWS environments and teleop (`env/pusht_wm_env.py`, `collect/`) still assume the ALOHA
  action layouts and `camera_1_color`; only training is adapted on this branch. The rope
  world-model environment, teleop, BC and DICE-RL are in `rl/dice/yam_rope`.
- A world-model teleop has to keep its targets inside the reached range and respect the speeds
  in the data: the left arm's commanded step is 3.5 mm at p90 and 5.5 mm at p99, the right
  arm's 8 mm and 9.5 mm (the limit is 10 mm for both).
- The camera frame is up to 48 ms older than the joint reading of the same step. At the usual
  speed (3-4 mm per step) that is under 2 mm, less than half a pixel of the 128 px frame
  (4-6 mm per pixel on the table), so the action is left as recorded.
