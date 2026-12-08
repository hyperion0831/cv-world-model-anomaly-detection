#!/usr/bin/env python
"""Run the PushT BC policy (trained inside our world model) on the real ALOHA.

WHAT IT IS
  scripts/data_collection/collect_real_aloha.py with the master arms replaced by the BC policy. The robot side is
  the same as there AND as keyboard_control_aloha.py (same RealAlohaEnv, 10 Hz, the same exec_actions call): every
  command goes through keyboard_control_aloha.CommandPath -- normalise -> clip to [-1, 1] -> metres -> exec_actions --
  so what was tested with the keyboard is exactly what the policy drives.

THE POLICY'S INPUT, AS IN THE WORLD MODEL (rl/dice/wm_wrapper.py, the env it was trained and scored in)
  rgb    the camera's centre crop resized to 128 (the WM's image) with the goal T outline drawn in (goal_overlay)
  state  the last command, normalised (the WM env's state); the first step of an episode uses the measured gripper
         positions (forward kinematics of the puppet joints) -- --state achieved uses those every step instead
  output a chunk of 4 commands (normalised), one executed per 10 Hz cycle. CHANGED (2026-10-15): by default the
         chunks are stitched with real-time chunking (rl/dice/rtc.py, --rtc-exec 2 --rtc-blend 0.5): the policy is
         re-queried every 2 cycles, the old chunk's 3rd step is executed at the query, its 4th is averaged 50/50
         with the new chunk's 2nd, then the new chunk continues -- no jump at chunk boundaries. --rtc-mode new
         (2026-10-17) uses the new chunk's 2nd step alone there instead of the average. --rtc-exec 0 is the old
         schedule (all 4 executed, then the next chunk). The `state` fed back is the command actually sent.
  torque the puppet joints' present current (mA, interactive_world_sim/real_world/joint_effort.py) is shown in the
         camera window, kept per step in policy_log/episode_N.npz (effort) and summarised per episode in
         episodes.jsonl (effort_abs_max / effort_abs_mean per joint, effort_arm_abs_max) -- for the
         safety comparison; the collector's hdf5 also carries it as obs/joint_effort.
  stop   the box criterion of the WM evaluation: CV (REAL preset) T pose on the 128 image within 4 px AND 6 deg of the
         goal, or the step cap (400, the WM ladder's)

AN EXPERIMENT
  1. n          pick a start pose (green outline in the camera window); place the real T on it -- while not running,
                the window shows how far the detected T is from that start pose ("T vs start")
  2. h          grippers to HOME (the start pose of every demo), 5 mm per cycle
  3. c          the policy runs; the episode is recorded (the collector's hdf5 + video) and stops by itself on success
                or at the cap
     s          stop early and save;  backspace  drop the episode;  q  quit
  Red outline = the target. A log line per episode goes to <output-dir>/episodes.jsonl.

WHAT IS SAVED PER EPISODE N (in <output-dir>)
  episode_N.hdf5, videos/N/0.mp4   the collector's recording (raw camera, 30 fps)
  videos/N/annotated.mp4           the "BC policy" window as it ran (10 fps): start (green) and target (red) T, the
                                   commanded grippers, the step and the T's error to the target
  policy_log/episode_N.npz         per step: state, command, the T's error to the target, success
  (annotate_bc_videos.py makes annotated.mp4 for episodes recorded before it was written live)

usage (the iws env, from the repo root):
  python scripts/data_collection/pusht_bc_policy_aloha.py [--bundle rollout/pusht] [--difficulty easy|medium|hard | --starts <json>]
  CHANGED (2026-11-06, rollout branch): the BC is always the bundle's (bc.pt + bc_cfg.yaml; the --ckpt / --cfg overrides are gone).
  bundle: --bundle, default rollout/pusht = the rollout package (rollout/, not in git: copy the folder to the robot workstation;
  its TASK.md describes the task).
  starts: --difficulty (CHANGED, ADDED 2026-11-08) picks the bundle's start set: easy (default, <bundle>/starts.json, +-5 px / +-15 deg),
  medium (starts_medium.json, +-5 px / +-30 deg), hard (starts_full_test15.json, +-10 px / +-30 deg); any other json: --starts <json>
  (not together with --difficulty). The level is logged per episode in episodes.jsonl ("difficulty"); a level other than easy writes to
  the output folder + "_<level>" by default.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyboard_control_aloha import (DIFFICULTY_RANGE, DIFFICULTY_STARTS, FREQUENCY, REPO, TOP_CAMERA_SERIAL, CommandPath,  # noqa: E402
                                    crop128, draw_task, goal_pose, load_bundle, make_env, put_text, read_robot,
                                    resolve_starts, step_towards, task_panel, wrist_world_xy)   # CHANGED (2026-11-08): + difficulty
from env.pusht_assets import BOX_ANG_TOL, BOX_POS_TOL, box_dist, draw_goal_outline, pose_errors   # noqa: E402
from rl.dice.convert import t_template                                                      # noqa: E402
from rl.dice.rtc import ChunkExecutor, latency_summary, measure_latency                     # noqa: E402  (2026-10-15)
from interactive_world_sim.real_world.joint_effort import effort_summary, effort_text, read_effort   # noqa: E402
from rollout_safety import (SAFETY_JSON, SafetyMonitor, ask_key, confirm_stop_key, describe_error, discard_episode,  # noqa: E402
                            draw_boxes, is_stop_key, motor_errors, other_rollouts, recover_motors, HOLD_S,
                            shutdown_env,
                            sleep_until)   # CHANGED (2026-10-19 / 10-21): limits, stop pedal, motor faults

CAP = 400                 # steps; the WM ladder's cap for this task (the demos took 133-353 steps)
BUNDLE = "rollout/pusht"   # CHANGED (2026-11-06, rollout branch): the one task bundle inside the rollout package (repo-relative)
HOME_STEP_M = 0.005       # HOME ramp, as the keyboard script
MIN_SAVE_STEPS = 5        # RealAlohaEnv records from the cycle after start_episode and drops the first two actions:
                          # a shorter episode has nothing to save (end_episode crashes on it), so it is dropped instead


class BCPolicy:
    """The flow-matching BC of rl/dice (dice-rl pretrain), called as rl/dice/evaluate_wm.run_episode calls it."""

    def __init__(self, ckpt: str, cfg: str, goal: dict, norm, device: str = "cuda:0", weights: str = "model",
                 flow_steps: int | None = None, act_steps: int = 4, state_source: str = "last_command"):
        import hydra
        from omegaconf import OmegaConf
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        # this runner sends the policy's output to the robot as ABSOLUTE targets. A policy trained on increments
        # (rl/dice/delta_action.py: env.specific.delta_action in its cfg) outputs steps, not positions -- refuse it here
        # instead of driving the arms to wherever those numbers point.
        if OmegaConf.select(OmegaConf.load(cfg), "env.specific.delta_action", default=None) is not None:
            raise SystemExit(f"{cfg}: this policy acts in increments (env.specific.delta_action); the real-robot runner "
                             "executes absolute targets only")
        self.model = hydra.utils.instantiate(OmegaConf.load(cfg).model).to(device)
        sd = torch.load(ckpt, map_location=device, weights_only=False)
        self.model.load_state_dict(sd[weights])        # rl/dice/README.md: evaluate with `model`, never `ema`
        self.model.eval()
        if flow_steps is not None:
            self.model.flow_steps = int(flow_steps)
        self.epoch = int(sd.get("epoch", -1))
        self.goal, self.norm, self.device = goal, norm, device
        self.act_steps, self.state_source = int(act_steps), state_source
        self._tpl = t_template(128)
        self.last_cmd_norm: np.ndarray | None = None
        # the first call takes ~0.3 s (CUDA / cuDNN warm-up) -- longer than a 10 Hz cycle may run before its command is
        # late (RealAlohaEnv drops late commands); pay it here, not in the first step of an episode.
        # CHANGED (2026-10-15): the warm-up is followed by a timed benchmark (rl/dice/rtc.measure_latency): `bench`
        # is printed at start-up (report_latency) and written into every episode's record.
        self.bench = measure_latency(self.act, {"rgb": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(4, np.float32)})

    def reset(self) -> None:
        self.last_cmd_norm = None

    def observation(self, rgb128: np.ndarray, achieved_world: np.ndarray) -> dict:
        """{rgb: the 128 image + goal outline, state: normalised (4,)} -- what IWSPushTWMWrapper hands the policy."""
        rgb = draw_goal_outline(np.ascontiguousarray(rgb128.copy()), self.goal, self._tpl)
        measured = np.clip(self.norm.normalize(achieved_world), -1.0, 1.0)
        use_measured = self.state_source == "achieved" or self.last_cmd_norm is None
        state = measured if use_measured else self.last_cmd_norm
        return {"rgb": rgb, "state": np.asarray(state, np.float32)}

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        """-> (act_steps, 4) normalised commands (rl/dice/evaluate_wm.py run_episode: same cond, same slice)."""
        cond = {"rgb": torch.from_numpy(obs["rgb"].transpose(2, 0, 1)[None, None]).float().to(self.device),
                "state": torch.from_numpy(obs["state"][None, None]).to(self.device)}
        traj = self.model(cond=cond).trajectories.cpu().numpy()[0]
        return np.clip(traj[:self.act_steps].astype(np.float64), -1.0, 1.0)

    def sent(self, cmd_world: np.ndarray) -> None:
        """Book the command that was actually sent (metres) as the next state."""
        self.last_cmd_norm = np.clip(self.norm.normalize(cmd_world), -1.0, 1.0)


def pose_as_goal(pose) -> dict:
    """(cx, cy, theta_deg) in the 128-px image -> the goal dict pose_errors takes (to compare the T with a start pose)."""
    th = np.radians(float(pose[2]))
    return dict(cx=float(pose[0]), cy=float(pose[1]), sin_theta=float(np.sin(th)), cos_theta=float(np.cos(th)))


def report_latency(bench: dict, ex: ChunkExecutor) -> None:
    """Print the start-up benchmark against the control cycle; warn when a query is likely to run the cycle late
    (CommandPath.send: a cycle over 0.2 s loses its command, and the policy input of the next cycle is already stale)."""
    cycle_ms = 1000.0 / FREQUENCY
    print(f"[latency] policy call {bench['mean_ms']:.0f} ms mean, {bench['p95_ms']:.0f} p95, {bench['max_ms']:.0f} max "
          f"({bench['n']} timed calls); cycle {cycle_ms:.0f} ms, a query every {ex.period} cycles")
    if bench["p95_ms"] > 0.6 * cycle_ms:
        print(f"WARNING: p95 {bench['p95_ms']:.0f} ms is over 60% of the {cycle_ms:.0f} ms cycle -- commands will arrive "
              f"late when the rest of the cycle (camera, CV check, display) adds up; see episodes.jsonl overrun_cycles")


class BoxCheck:
    """The WM evaluation's success: CV (REAL preset) pose of the T on the clean 128 image, pos <= 4 px AND ang <= 6 deg."""

    def __init__(self, goal: dict):
        from env.cv_labeler import CVLabeler
        self.goal, self.labeler = goal, CVLabeler(preset="REAL", resolution=128)

    def __call__(self, rgb128: np.ndarray, target: dict | None = None) -> dict:
        """Against the goal by default; target = pose_as_goal(start pose) checks the placement of the T instead."""
        r = self.labeler.label(rgb128)
        if not r.success:
            return dict(cv_ok=False, pose=None, pos_err=np.nan, ang_err=np.nan, box_dist=np.inf, success=False)
        pos_err, ang_err = pose_errors((r.cx, r.cy, r.theta_deg), self.goal if target is None else target)
        bd = box_dist(pos_err, ang_err, BOX_POS_TOL, BOX_ANG_TOL)
        return dict(cv_ok=True, pose=(float(r.cx), float(r.cy), float(r.theta_deg)), pos_err=float(pos_err),
                    ang_err=float(ang_err), box_dist=float(bd), success=bool(bd <= 1.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", default=BUNDLE, help="the task bundle (normaliser, goal, calibration, HOME, BC, starts, TASK.md)")
    ap.add_argument("--difficulty", default=None, choices=list(DIFFICULTY_STARTS),
                    help="the start set (CHANGED, ADDED 2026-11-08): " + "; ".join(f"{k} = {v} ({DIFFICULTY_RANGE[k]})" for k, v in DIFFICULTY_STARTS.items())
                         + "; default easy")
    ap.add_argument("--starts", default=None, help="a starts json (home_m + draws[].T_start); default: <bundle>/starts.json (= --difficulty easy)")
    ap.add_argument("--state", default="last_command", choices=["last_command", "achieved"])
    # CHANGED (ADDED 2026-10-15): real-time chunking (rl/dice/rtc.py). Default ON: the chunk of 4 is still predicted,
    # but the policy is re-queried every 2 steps: at the query the OLD chunk's step is executed, the next step is
    # 50/50 old/new, then the new chunk continues -- no jump at chunk boundaries. --rtc-exec 0 = the old schedule
    # (execute all 4, then re-query). The checkpoint is untouched.
    ap.add_argument("--rtc-exec", type=int, default=2, help="RTC: steps between policy queries (0 = off)")
    ap.add_argument("--rtc-blend", type=float, default=0.5, help="RTC, mode blend: weight of the NEW chunk in the overlap")
    # CHANGED (ADDED 2026-10-17, user): the stitch mode -- blend (the --rtc-blend average) or new (0% old, 100% new)
    ap.add_argument("--rtc-mode", choices=("blend", "new"), default="blend",
                    help="RTC: overlap step = blend of both chunks (blend) or the new chunk alone (new)")
    ap.add_argument("--flow-steps", type=int, default=None, help="override the BC's sampling steps (default: trained 10)")
    ap.add_argument("--cap", type=int, default=CAP, help="episode cap in steps")
    ap.add_argument("--no-early-stop", action="store_true", help="run to the cap; success is only logged")
    ap.add_argument("--camera-serial", default=TOP_CAMERA_SERIAL, help="the top camera's serial (the only one opened, camera_0)")
    ap.add_argument("--output-dir", "-o", default=None,
                    help="default data/real_bc_runs/<YYYYMMDD> (+ _<level> for medium / hard, so the levels do not share a folder)")   # CHANGED (2026-11-08)
    ap.add_argument("--device", default="cuda:0")
    # CHANGED (ADDED 2026-10-19): the safety layer (rollout_safety.py): per-arm box, per-joint current limit, stop pedal
    ap.add_argument("--safety", default=str(SAFETY_JSON), help="the limits json (default: rollout_safety.json)")
    ap.add_argument("--skip-stop-check", action="store_true", help="do not ask for a stop-pedal press at start-up")
    ap.add_argument("--start", type=int, default=0, help="the start pose to begin with (index into the starts: 0-19, hard 0-14; n moves on)")   # 2026-10-21
    args = ap.parse_args()

    from interactive_world_sim.utils.keystroke_counter import Key, KeyCode, KeystrokeCounter
    from yixuan_utilities.kinematics_helper import KinHelper
    bundle = load_bundle(args.bundle)
    starts_path, difficulty = resolve_starts(bundle["path"], args.starts, args.difficulty)   # CHANGED (2026-11-06, rollout branch; 2026-11-08: --difficulty)
    if args.output_dir is None:
        args.output_dir = str(REPO / "data/real_bc_runs" / (time.strftime("%Y%m%d") + ("" if difficulty in ("easy", "custom") else f"_{difficulty}")))
    starts = json.loads(starts_path.read_text())
    bundle["start_poses"] = [d["T_start"] for d in starts["draws"]]
    bundle["home_m"] = np.asarray(starts.get("home_m", bundle["home_m"]), np.float64)
    ckpt, cfg = str(bundle["path"] / "bc.pt"), str(bundle["path"] / "bc_cfg.yaml")        # CHANGED (2026-11-06, rollout branch)
    policy = BCPolicy(ckpt, cfg, bundle["goal"], bundle["norm"], args.device, state_source=args.state,
                      flow_steps=args.flow_steps)
    check = BoxCheck(bundle["goal"])
    path = CommandPath(bundle["norm"])
    safety = SafetyMonitor(args.safety)                                         # CHANGED (ADDED 2026-10-19)
    print(safety.describe())
    home = safety.clip(bundle["home_m"])
    if not np.allclose(home, bundle["home_m"]):
        print(f"WARNING: HOME {np.round(bundle['home_m'], 3)} is outside the safety box; homing goes to {np.round(home, 3)}")
    ex = ChunkExecutor(policy.act_steps, args.rtc_exec or None, args.rtc_blend, args.rtc_mode)   # the execution schedule
    print(f"[exec] {ex.describe()}")
    report_latency(policy.bench, ex)                                              # CHANGED (ADDED 2026-10-15)
    out = Path(args.output_dir)
    (out / "policy_log").mkdir(parents=True, exist_ok=True)
    print(f"[bc] {ckpt} (epoch {policy.epoch}), state = {args.state}, cap {args.cap}, goal {np.round(goal_pose(bundle['goal']), 1)}")
    print(f"[starts] difficulty {difficulty}" + (f" ({DIFFICULTY_RANGE[difficulty]})" if difficulty in DIFFICULTY_RANGE else "")
          + f": {len(bundle['start_poses'])} starts from {starts_path}")                         # CHANGED (ADDED 2026-11-08)

    if other_rollouts():                                                        # CHANGED (ADDED 2026-10-21)
        pids = " ".join(map(str, other_rollouts()))
        raise SystemExit(f"another rollout is still running (PIDs {pids}): it would obey the same keys and command the "
                         f"arms too. Quit it with q, or: kill -9 {pids}")
    kin_helper = KinHelper(robot_name="trossen_vx300s")
    env = make_env(str(out), args.camera_serial)
    keys = KeystrokeCounter()
    keys.start()
    cv2.setNumThreads(1)
    time.sleep(1.0)
    if not args.skip_stop_check and not confirm_stop_key(keys):                 # CHANGED (ADDED 2026-10-19)
        keys.stop()
        shutdown_env(env)
        os._exit(0)
    if motor_errors():                                                           # CHANGED (ADDED 2026-10-21)
        print("WARNING: a puppet motor reports an error (above) -- press r or m to reboot it before starting")

    def show_start(i: int) -> None:
        if env.multi_cam_vis is not None:
            env.multi_cam_vis.set_goal_img(task_panel(bundle["start_poses"][i], bundle["goal"], env.multi_cam_vis.goal_img.shape))

    draw_i, mode = args.start % len(bundle["start_poses"]), "idle"   # idle | homing | running
    show_start(draw_i)
    cmd = None                                # the last command sent (metres)
    step, rows = 0, []
    placed: dict = {}                         # the T vs the start pose when c was pressed
    video = None                              # videos/N/annotated.mp4 of the running episode (cv2.VideoWriter)
    safety_msg = ""                           # the last safety stop, shown until the next h / c
    last_saved = None                         # the episodes.jsonl record of the episode just saved (for r)
    hold_until = 0.0                          # keep holding in place until then (monotonic), after a stop
    last_idle_warn = 0.0
    print("Ready.  n next start | h HOME | c run | s stop+save | r discard+reboot+redo | m keep+reboot+next | "
          "backspace drop | q quit")

    def close_video() -> None:
        nonlocal video
        if video is not None:
            video.release()
            video = None

    def finish(ended: str, safety_stop: str | None = None) -> None:
        nonlocal mode, step, rows, last_saved
        close_video()
        if step < MIN_SAVE_STEPS:
            env.drop_episode()
            print(f"[episode {env.episode_id}] {ended} after {step} steps -- too short to save, dropped")
            mode, step, rows, last_saved = "idle", 0, [], None
            return
        env.end_episode(curr_outdir=str(out), incr_epi=True)
        ep = env.episode_id - 1
        if rows:
            np.savez_compressed(out / "policy_log" / f"episode_{ep}.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
        hit = next((r["t"] for r in rows if r["success"]), -1)
        rec = dict(episode=ep, start_draw=draw_i, start_pose=bundle["start_poses"][draw_i], starts=str(starts_path), difficulty=difficulty, steps=step, ended=ended,
                   first_success_step=hit, min_box_dist=float(min((r["box_dist"] for r in rows), default=np.inf)),
                   t_vs_start_px=placed.get("pos_err"), t_vs_start_deg=placed.get("ang_err"),
                   ckpt=ckpt, bundle=str(bundle["path"]), state=args.state, when=time.strftime("%Y-%m-%d %H:%M:%S"),
                   rtc=ex.config(), **effort_summary([r["effort"] for r in rows]),      # CHANGED (2026-10-15)
                   safety_stop=safety_stop, safety=safety.config(),                       # CHANGED (2026-10-19)
                   infer_bench=policy.bench,
                   **latency_summary([r["infer_ms"] for r in rows], [r["busy_ms"] for r in rows], 1000.0 / FREQUENCY))
        with open(out / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        last_saved = rec
        print(f"[episode {ep}] {ended} after {step} steps (first success at step {hit})")
        mode, step, rows = "idle", 0, []

    def hold() -> None:
        """Command each gripper to where it is now (the motors stop pushing), effective ~0.1 s from now."""
        nonlocal cmd
        cmd = path.send(env, path.clip_world(achieved), time.monotonic(), joints, base, kin_helper)

    def safe_stop(reason: str) -> None:
        """CHANGED (ADDED 2026-10-19): rollout_safety.py's stop -- hold, end the episode (saved) or the homing."""
        nonlocal mode, safety_msg, hold_until
        if mode == "idle":
            return
        hold()
        hold_until = time.monotonic() + HOLD_S
        if mode == "running":
            finish(reason.split(":")[0], reason)
        mode = "idle"
        safety_msg = f"STOP: {reason}"
        print(f"\n*** {safety_msg} -- both grippers held where they are ***")

    def redo() -> None:
        """CHANGED (ADDED 2026-10-21): r -- hold, discard the running episode or the one just saved, reboot the
        faulty motors (rollout_safety.recover_motors), back to that episode's start pose."""
        nonlocal mode, step, rows, draw_i, last_saved, safety_msg, hold_until
        if mode != "idle":
            hold()
            hold_until = time.monotonic() + HOLD_S
        if mode == "running":
            what = f"the RUNNING episode {env.episode_id} (start pose {draw_i})"
        elif last_saved is not None:
            what = (f"the SAVED episode {last_saved['episode']} (start pose {last_saved['start_draw']}, "
                    f"ended {last_saved['ended']})")
        else:
            what = None
        q = f"Discard {what} and reboot the faulty motors?" if what else "Reboot the faulty motors?"
        if not ask_key(keys, q, on_tick=(hold if mode != "idle" else None)):
            print("redo cancelled")
            return
        if mode == "running":
            close_video()
            env.drop_episode()
            print(f"discarded the running episode {env.episode_id}")
        elif last_saved is not None:
            discard_episode(out, last_saved)
            if int(last_saved["episode"]) == env.episode_id - 1:
                env.episode_id -= 1                 # the redo takes the discarded episode's number
            draw_i = int(last_saved["start_draw"])
            show_start(draw_i)
            print(f"discarded the saved episode {last_saved['episode']}")
        mode, step, rows, last_saved = "idle", 0, [], None
        ok = recover_motors()
        safety_msg = "" if ok else "STOP: a motor is still faulty -- power-cycle that arm"
        print(f"redo: start pose {draw_i} -- press h (HOME), then c" if ok else "redo: " + safety_msg)

    def keep_and_next() -> None:
        """CHANGED (ADDED 2026-10-21): m -- KEEP the episode (a running one is held, stopped and saved), reboot the
        faulty motors (rollout_safety.recover_motors), move on to the next start pose. r is the discard-and-redo twin."""
        nonlocal mode, draw_i, safety_msg, hold_until
        if mode != "idle":
            hold()
            hold_until = time.monotonic() + HOLD_S
        nxt = (draw_i + 1) % len(bundle["start_poses"])
        if mode == "running":
            what = f"Stop and SAVE the running episode {env.episode_id} (start pose {draw_i})"
        elif last_saved is not None:
            what = f"Keep the saved episode {last_saved['episode']} (start pose {last_saved['start_draw']}, ended {last_saved['ended']})"
        else:
            what = "Keep everything"
        if not ask_key(keys, f"{what}, reboot the faulty motors and go to start pose {nxt}?",
                       on_tick=(hold if mode != "idle" else None)):
            print("cancelled")
            return
        if mode == "running":
            finish("stopped", "stopped: m key (keep the episode, reboot the motors, next start pose)")
        mode = "idle"
        ok = recover_motors()
        draw_i = nxt
        show_start(draw_i)
        safety_msg = "" if ok else "STOP: a motor is still faulty -- power-cycle that arm"
        print(f"next: start pose {draw_i} -- press h (HOME), then c" if ok else "next: " + safety_msg)

    dt = 1.0 / FREQUENCY
    quit_now = False
    slow_warned = False                       # one live latency warning per episode (the record has the full count)
    while not quit_now:
        t_start = time.monotonic()
        t_cycle_end = t_start + dt
        obs_env = env.get_obs_async()
        frame, joints, base, achieved = read_robot(obs_env, kin_helper)
        effort = read_effort(obs_env)         # CHANGED (ADDED 2026-10-15): the puppet joints' present current (mA)
        wrist = wrist_world_xy(joints, base, kin_helper)   # CHANGED (2026-10-19): unclipped, for the safety checks
        rgb128 = crop128(frame)
        if cmd is None:
            cmd = path.clip_world(achieved)

        for k in keys.get_press_events():
            if k == KeyCode(char="q"):
                safe_stop("quit: q pressed")
                quit_now = True
            elif k == KeyCode(char="n") and mode != "running":
                draw_i = (draw_i + 1) % len(bundle["start_poses"])
                show_start(draw_i)
            elif k == KeyCode(char="h") and mode != "running":
                mode, safety_msg, hold_until = "homing", "", 0.0
            elif k == KeyCode(char="c") and mode != "running" and check(rgb128)["success"]:
                print("not started: the T is already at the target (red) -- put it on the green start outline first")
            elif k == KeyCode(char="c") and mode != "running" and (bad := motor_errors()):
                # CHANGED (ADDED 2026-10-21): no episode on a faulty motor (10-21: three episodes ran on a dead waist)
                print("not started: " + ", ".join(f"{a} {j} {describe_error(c)}" for (a, j), c in bad.items())
                      + " -- press r (discard + redo) or m (keep + next) to reboot it")
            elif k == KeyCode(char="c") and mode != "running" and float(np.abs(wrist - home).max()) > 0.01:
                # CHANGED (2026-10-19): refuse instead of warn, on the TRUE wrist position (the clipped one reads a
                # wrist behind the workspace edge, e.g. the power-on pose 5.8 cm behind HOME, as sitting on it)
                print(f"not started: the wrists are {float(np.abs(wrist - home).max()) * 100:.1f} cm from HOME -- press h "
                      f"first (the demos all start at HOME)")
            elif k == KeyCode(char="c") and mode != "running":
                placed = check(rgb128, pose_as_goal(bundle["start_poses"][draw_i]))
                env.start_episode(t_start - time.monotonic() + time.time(), curr_outdir=str(out))
                video = cv2.VideoWriter(str(out / "videos" / str(env.episode_id) / "annotated.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), FREQUENCY, (frame.shape[1], frame.shape[0]))
                keys.clear()
                policy.reset()
                ex.reset()
                safety.reset()
                last_saved = None
                hold_until = 0.0
                safety_msg = ""
                slow_warned = False
                mode, step, rows = "running", 0, []
                print(f"running from start pose {draw_i} (T vs start: "
                      + (f"{placed['pos_err']:.1f} px, {placed['ang_err']:.1f} deg)" if placed["cv_ok"] else "not detected)"))
            elif k == KeyCode(char="m"):                    # CHANGED (ADDED 2026-10-21): keep, reboot, next pose
                keep_and_next()
            elif k == KeyCode(char="r"):                    # CHANGED (ADDED 2026-10-21): redo this start pose
                redo()                                      # (no keys.clear: a stop key during its question must survive)
            elif is_stop_key(k):                            # CHANGED (2026-10-19): the pedal, in every mode
                safe_stop("stopped: stop key")
                keys.clear()
            elif k == Key.backspace and mode == "running":
                hold()                                      # the question below blocks the loop
                if ask_key(keys, "Drop this episode?", on_tick=hold):
                    close_video()
                    env.drop_episode()
                    keys.clear()
                    mode, step, rows = "idle", 0, []
                    print("dropped")

        reason = safety.check(effort, wrist, check_box=(mode == "running"))       # CHANGED (ADDED 2026-10-19)
        if reason and mode != "idle":
            safe_stop(reason)
        elif reason and time.monotonic() - last_idle_warn > 5.0:
            print(f"WARNING (idle, nothing commanded): {reason}")
            last_idle_warn = time.monotonic()
        if mode == "idle" and time.monotonic() < hold_until:   # CHANGED (2026-10-21): keep the stop's hold fresh
            hold()
        status, ended = mode, None
        if mode == "homing":
            cmd = path.send(env, safety.clip(step_towards(cmd, home, HOME_STEP_M)), t_cycle_end, joints, base, kin_helper)
            if float(np.abs(cmd - home).max()) < 1e-4:
                mode = "idle"
        elif mode == "running":
            obs = policy.observation(rgb128, achieved)
            cmd_norm = ex.act(obs, policy.act)                  # rl/dice/rtc.py: queries every period, RTC-stitched
            cmd = path.send(env, safety.clip(bundle["norm"].unnormalize(cmd_norm)), t_cycle_end, joints, base, kin_helper)
            policy.sent(cmd)
            step += 1
            res = check(rgb128)
            rows.append(dict(t=step, achieved=achieved, state=obs["state"], cmd_norm=cmd_norm, cmd_world=cmd,
                             box_dist=res["box_dist"], pos_err=res["pos_err"], ang_err=res["ang_err"], success=res["success"],
                             effort=effort, wrist=wrist, rtc_w=ex.last["w_new"], rtc_q=ex.last["queried"],
                             infer_ms=ex.last["infer_ms"], busy_ms=np.nan))   # busy_ms is filled at the cycle's end
            if ex.last["queried"] and ex.last["infer_ms"] > 0.6 * dt * 1000.0 and not slow_warned:
                print(f"WARNING: step {step}: the policy call took {ex.last['infer_ms']:.0f} ms of the {dt * 1000:.0f} ms cycle")
                slow_warned = True
            status = (f"running step {step}/{args.cap}  " + (f"pos {res['pos_err']:.1f}px ang {res['ang_err']:.1f}deg" if res["cv_ok"] else "T not detected")
                      + ("  SUCCESS" if res["success"] else ""))
            if res["success"] and not args.no_early_stop and step >= MIN_SAVE_STEPS:
                ended = "success"                               # finished after this cycle's frame is in the video
            elif step >= args.cap:
                ended = "cap"

        lines = [f"episode {env.episode_id}  start pose {draw_i}  {status}"]
        if mode != "running":                                   # placing the T: how far it is from the green outline
            pl = check(rgb128, pose_as_goal(bundle["start_poses"][draw_i]))
            lines.append("T vs start: " + (f"{pl['pos_err']:.1f} px  {pl['ang_err']:.1f} deg" + ("  OK" if pl["success"] else "")
                                           if pl["cv_ok"] else "T not detected"))
        vis = frame[:, :, ::-1].copy()
        draw_task(vis, bundle["start_poses"][draw_i], bundle["goal"], cmd, bundle["calib_A"], bundle["calib_c"], cam=bundle["cam"])
        draw_boxes(vis, safety, bundle["cam"])
        put_text(vis, lines + [effort_text(effort)] + ([safety_msg] if safety_msg else []))
        if video is not None:
            video.write(vis)
        if ended:
            finish(ended)
        cv2.imshow("BC policy (q quit)", vis)
        pol = policy.observation(rgb128, achieved)["rgb"]
        cv2.imshow("policy input (128 px)", cv2.resize(pol[:, :, ::-1], (384, 384), interpolation=cv2.INTER_NEAREST))
        cv2.pollKey()

        # CHANGED (ADDED 2026-10-15): this cycle's busy time (obs -> command sent -> display) into this step's row
        if mode == "running" and rows:
            rows[-1]["busy_ms"] = (time.monotonic() - t_start) * 1000.0
        sleep_until(t_start + dt, keys)                 # CHANGED (2026-10-19): a stop key cuts the wait short
        if 1.0 / (time.monotonic() - t_start) < FREQUENCY - 1:
            print(f"Warning: control loop below {FREQUENCY - 1:.0f} Hz")

    keys.stop()
    shutdown_env(env)                         # CHANGED (2026-10-21): time-limited, kills what is left
    cv2.destroyAllWindows()
    print("bye", flush=True)
    os._exit(0)                               # no hang in interpreter teardown (multiprocessing finalizers)


if __name__ == "__main__":
    main()
