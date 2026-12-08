# YAM rig status

## 2026-11-18 (end of day 1)

Goal: collect ~200 min of rope-routing play data on the bimanual YAM for IWS training
(ALOHA is busy). The desktop and the YAM belong to Prof. Carl's group (shared use).

### Done

- Software (branch `yam`, uncommitted): `rig.py`, `arm_pair.py`, `geometry.py`,
  `episode_writer.py`, `scripts/data_collection/{collect_real_yam,yam_check}.py`,
  `scripts/calibration/calibrate_yam.py`, `tests/real_world/test_yam_geometry.py`. See README.md.
- Environment: `~/Documents/jiayu/.venv-yam` (py3.11 via `~/.local/bin/uv`), upstream i2rt
  `234d895` cloned editable at `~/Documents/jiayu/i2rt`.
- Fixed `single_realsense.py` for the D405 (no separate color sensor, crashed on start).
- Smoke-tested end to end with simulated arms + the real cameras: teleop sync, recording,
  auto-save at total_steps, e-stop deletes the episode, reboot. 10 Hz loop holds
  (100.1 ms mean), camera frames <= 43 ms old. hdf5 matches the ALOHA keys
  (`ee_pos`, `full_joint_pos`, `world_t_robot_base`, intrinsics / extrinsics) plus metadata.
- Size: 2.8 MB per step (3 x 640x480 RGB, uncompressed) -> ~330 GB for 200 min.
  Disk had 838 GB free; an external drive is an option (`-o` on the drive).
- Calibration board on the table detected by all three cameras: ChArUco 12 x 9,
  30 mm squares (30.1 mm measured with D435i depth), ~21 mm markers, DICT_5X5_250.
  Reprojection: scene 0.40 px, wrist 335122270956 0.09 px, wrist 352122271006 0.22 px.
- `sudo` without password for `/usr/sbin/ip` and `/usr/bin/udevadm`
  (`/etc/sudoers.d/robopil123-can`). `gh` at `~/.local/bin/gh`, credential helper set for
  this repo only.

### Hardware state at end of day

| arm | CANable | motors |
|---|---|---|
| right leader  | `can_leader_r` ok | 1-6 answer |
| right follower| `can_follower_r` ok | 1-7 answer |
| left follower | `can_follower_l` ok | 1-7 answer |
| left leader   | `can_leader_l` ok | **none answer** |

### Open issues

1. **Left leader not powered.** Its power brick shows a **blue** LED; the other three show
   green. The CAN bus sees no node (frames not ACKed). Next: compare the brick's label with a
   green one, check the DC plug and CAN cable at the arm base, power-cycle the brick (30 s),
   then swap with an identical green brick. If a good brick also turns blue on this arm, suspect
   a short in the cable / arm: stop powering it and ask Carl's group / I2RT.
2. **CANables fall into DFU mode when the USB hub resets.** The right-follower and
   left-leader adapters sat on the VIA hub (with the cameras); the hub dropped out around 16:48
   and both came back as `0483:df11 DFU in FS Mode`. Replugging them directly into the PC fixed
   it. Keep all four CANables on PC ports, not on the hub.
3. **Scene camera (D435i 317222070925) aims too high** (mostly wall, board's near half cut
   off). Re-aim it for the rope workspace *before* the scene calibration.
4. **Wrist camera left/right mapping not verified** (`rig.py`: right = 352122271006,
   left = 335122270956 is a guess). Check with `yam_check.py --view` while moving one gripper.
5. **Not tested on real arms yet**: teleop gains, `track_err_limit` (0.5 rad / 0.5 s),
   rate limit (4 rad/s), gripper mapping (handle 0..1 -> linear_4310 0..1), leader arm type
   (`yam`, teaching handle v1) all need a first real run with the e-stop at hand.
6. **GitHub token** has very broad scopes (delete_repo, admin:org, ...) and sits in this
   shared account's keyring. Replace it with a `repo`-only token.

### Update 2026-11-18 evening

Left leader fixed: on a known-good power brick (green) and on the known-good `can_leader_r`
adapter it still showed no node on the bus; after reconnecting it with the original wiring it
answers. `yam_check.py` prints `ALL OK` (4 arms + 3 cameras). Issue 1 resolved; the brick that
showed blue is still suspect, keep an eye on it.

Scene camera re-aimed by the user (with Carl's group's agreement to keep camera moves to a
minimum): now looks down at the rope workspace and fixtures. Reference view saved as
`calib/scene_reference.png`; compare against it before each session. Issue 3 resolved, scene
calibration still to do.

### Calibration (2026-11-18 night)

- Arm type corrected: the followers are **standard YAM** (`yam`), not YAM Ultra.
- Scene camera: calibrated (0.18 px, 69-80 corners). World = top of the 6 mm board, +z down,
  table at world z = +0.006 m.
- Left arm hand-eye: **good** (held-out 3.2 mm / 1.1 deg), saved.
- Right arm hand-eye: **coarse** (held-out ~15 mm / ~7 deg; base height 4 cm off the left
  arm's), saved with `handeye_right_quality = COARSE`. Three runs (hand-guided, auto replay,
  hand-guided again) all bad; capture timing, board, intrinsics, arm model and pushing on the
  camera (`hold_test`) ruled out.
- `joint_test` (one joint at a time, axis seen by the wrist camera): the **right follower's
  joint-5 axis is ~80 deg from joints 2/3/4 instead of 90** (left: 89 deg). Link 4 / the j4-j5
  wrist is bent or mis-assembled. A fitted link tilt (10.5 deg) explains part of it, but the
  rest is not repeatable (held-out still ~5 deg): suspect play in the right wrist (j4/j5 also
  read ~5 % more motion than the camera sees). Needs a mechanical check / I2RT.
- Leaders drop motors intermittently (left leader motor 2 "disabled", right leader motor 1
  silent): reseat the handle CAN / power cables.
- New tools: `calibrate_yam.py handeye_auto` (replay recorded poses), `hold_test`,
  `joint_test`; `ArmPair(follower_only=True)` and `Mode.GOTO`.

### Next session

1. Fix issue 1, then `yam_check.py` must print `ALL OK`.
2. First real teleop test without recording (`collect_real_yam.py -o /tmp/yam_test`, `e`,
   move slowly, try SPACE and `r`).
3. Re-aim the scene camera, then calibrate: `scene` -> `handeye --side right` ->
   `handeye --side left` -> `verify` (board must not move in between).
4. Collect.

### Shared machine notes

- Other users log in at the same time (cvlabusers since 2026-11-03, frontier_robotics).
  cvlabusers runs a long-lived `python -m ecwm.estop` (Carl's group's experiment_to_cwm e-stop
  daemon, files in `/dev/shm/ecwm_*`). Do not touch it; shutting the machine down kills it.
- Carl's group's own YAM tooling: `/home/cvlabusers/Appaji/i2rt` (read only for us).
- Never run `yam_check.py` while someone else drives the arms (its probe disables motors).

### Collection (2026-11-20 evening -> 2026-11-21 01:00)

- `data/yam/rope_routing_play`: **604 episodes, 200.3 min** (120175 steps, 323 GB), recorded with
  `--swap_leaders --continuous --target_minutes 200` (crossed teleop; new flags in
  `collect_real_yam.py`). Clamps aligned to `calib/scene_reference.png` (left ~17 mm, right
  ~10 mm off at the last check); scene camera had not moved (0.3 px).
- QA (all episodes): 10 Hz held (worst dt 0.103 s), camera frames <= 46 ms old, no black
  frames, 6 short episodes (operator 's'), 1 near-idle episode.
- 2 e-stops "left arm state is stale": the left follower is driven by `can_leader_r`, whose
  motor 1 keeps dropping out (~12 % of CAN frames unanswered). After the target was reached the
  right leader failed its startup motor check (motor 1). Reseat / inspect that handle's
  base cable before the next session.
- Fixed `EpisodeWriter.n_steps` crashing on a freshly started (empty) episode.

### Rope collection v2 (code 2026-11-23, not yet run on hardware)

Following the re-collection recommendations of 2026-11-21 (Yixuan's bimanual_rope setup):
`--ctrl ee` (xyz-only EE teleop; grippers point at each other, 60 deg down, fingers closing
front / back; mirrored clip box x 0.12-0.40, |y| 0.02-0.22, z 0.02-0.10 above the table, sized for the 47.7 cm
rope; relative handle mapping; 10 cm/s),
gripper lock (`g`), 12 conditions (`--per_condition`) and a per-episode
clamp check. See README "Rope collection v2". Tested in simulation with synthetic handles
(clip box, speed limit, orientation, gripper lock, conditions).
First hardware run (2026-11-23): the right gripper bottomed out ~5 cm higher than the left. Measured
with both arms compliant and the grippers pressed on the table: the table is at z = -4.4 cm in the
right base frame and +0.3 cm in the left one, i.e. the right base really stands ~4.7 cm higher (the
hand-eye calibration's 4.2 cm was right). Box heights are now above the table, per arm.
Plan: 25 episodes per condition first (300 x 20 s = 100 min).

### 2026-11-24: rope v2 first half collected

- **`data/yam/rope_v2`: 300 episodes, 100.0 min** (12 conditions x 25, 200 steps each), scene camera
  only, recorded with `--ctrl ee --per_condition 25 --continuous --swap_leaders --scene_only`.
  Export for upload (lossless gzip, README, `episodes.csv`, checksums): `data/yam/rope_v2_scene`, 31 GB.
- Settings: grippers pointing at each other, 60 deg down; box x 0.12-0.40, |y| 0.02-0.22,
  z 0.012-0.10 above the table; relative handle mapping; 10 cm/s; rope 47.7 cm.
- Two fixes before the collection (earlier v2 episodes were deleted and re-recorded):
  - Table heights re-measured by sliding the grippers over the table in the collection pose:
    -3.3 cm (right base frame), +0.5 cm (left). The earlier single-spot value for the right arm
    (-4.4 cm) made it run ~1 cm lower than intended.
  - The left gripper had one fingertip in the air. With both fingertips flat on the table the
    finger axis reads -4.6 deg (right) / -3.1 deg (left) in the model, so `EEControl.roll_deg`
    now trims the target orientation per arm (-3 / -8 deg about the approach axis).
- All 300 episodes checked (every array and frame, metadata, export read-back). In 105 episodes
  one arm's commanded path is under 25 cm (flagged in `episodes.csv`).
- Hardware: `can_leader_r` motor 1 still drops out (about 1 in 3 `yam_check` runs); both leader
  USB-CAN adapters fell off USB once (replugged); a `can_leader_l` link loss caused two e-stops.
- Not done: second half of the collection.

### 2026-11-27: IWS training on rope v2 (first half)

- New: `scripts/data_collection/build_yam_iws_dataset.py` (collection or its Google Drive zip parts
  -> train / val caches + `manifest.json`), `real_world/yam/iws_data.py` (what is stored and the
  per-step checks), `dataset=real_yam_dataset` (`RealYamDataset`), `tests/real_world/test_yam_iws_data.py`.
  How to use them: README.md, "Training an IWS world model on a collection".
- Action = the reached fingertip xyz of both arms, 6 numbers (`obs/ee_actual_task`); the commands
  are never read.
- Built from `rope_v2_scene` (all 300 episodes, checksums verified): train 276 episodes / 55,200
  steps, val 24 / 4,800 (the last 2 episodes of each of the 12 conditions), 128 x 128, whole frame.
- Checked:
  - the cached action equals `obs/ee_actual_task` of all 300 source episodes, read independently;
  - 2 optimizer steps + validation + checkpoint of stages 1, 2 and 3 in a row (CPU);
  - the stage-3 checkpoint loads through `env/wm_core.py` and dreams one step from 9 validation
    frames.

  Trained since: stage 1 50k steps, stage 2 40k (64 samples per step, lr 8e-5), stage 3 20k.
  The rope world model of `rl/dice/yam_rope` is that stage-3 20k checkpoint.
- Seen in the data, to keep in mind for teleop in the world model:
  - the left arm's commanded step is 3.5 mm at p90 and 5.5 mm at p99 (per session p99 4 to 8 mm),
    although its handle moves 10-13 mm per step at p90; the right arm's is 8 mm and 9.5 mm;
  - the reached point is on average 9 mm (right) / 5 mm (left) below the command and touches
    the table.
