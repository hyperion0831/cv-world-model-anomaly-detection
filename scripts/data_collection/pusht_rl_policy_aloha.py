#!/usr/bin/env python
"""Run a PushT DICE-RL policy (trained inside our world model) on the real ALOHA.

WHAT IT IS (2026-10-09, user: "参考 pusht_bc_policy_aloha.py 开发一套用于dice-rl全套的rollout，区别其实就是把RL推理的部分也加入")
  scripts/data_collection/pusht_bc_policy_aloha.py with the BC replaced by an RL checkpoint's policy. Everything on the robot side
  is that script's and is imported, not copied: RealAlohaEnv at 10 Hz, keyboard_control_aloha.CommandPath (normalise -> clip to
  [-1, 1] -> metres -> exec_actions), the policy observation (BCPolicy.observation: the 128 centre crop with the goal outline, state =
  the last command, the first step the measured grippers), the success check (BoxCheck: CV REAL preset, 4 px AND 6 deg), HOME, the
  recording and episodes.jsonl. Only the control loop below is a copy, with the policy swapped.

THE RL INFERENCE = rl/dice/evaluate_residual.residual_action, the exact call the world-model evaluation uses:
  max_q_min (default)  the checkpoint's DICE model (the frozen BC flow + the residual actor) draws --num-samples (16) action chunks
                       from noise; the critic ensemble picks the one with the highest minimum Q
  base                 the checkpoint's own frozen BC (the same path, for an RL-vs-BC comparison on the robot)
  standard             one sample, no critic
  A chunk of 4 commands, one per 10 Hz cycle. CHANGED (2026-10-15): stitched with real-time chunking by default
  (rl/dice/rtc.py, --rtc-exec 2 --rtc-blend 0.5: re-query every 2 cycles, the old chunk's 3rd step at the query, its 4th
  averaged 50/50 with the new chunk's 2nd, or --rtc-mode new: the new chunk's 2nd alone); --rtc-exec 0 = the old
  schedule (execute all 4, then the next chunk).
  TORQUE: the puppet joints' present current (mA) is logged per step (policy_log npz `effort`) and summarised per episode
  in episodes.jsonl (effort_abs_max / effort_abs_mean per joint, effort_arm_abs_max), as in the BC script.

CHANGED (2026-11-06, rollout branch): one task bundle provides everything the checkpoint was trained with.
CHECKPOINT: --ckpt is required (model_step_N.pth of a DICE-RL run; any path, the checkpoints are not in the rollout package). It is
  accepted only if it belongs to the bundle: (1) its frozen BC weights equal the bundle's bc.pt bit for bit, and (2) it records the
  same goal and units files (env.specific.goal / policy_normalizer) as the bundle's BC config (bc_cfg.yaml). Either failing refuses
  the checkpoint. The bundle's bc.pt (+ .hydra/), goal.pt and action_normalizer.json are then used; no recorded path is followed.
BUNDLE: --bundle, default rollout/pusht (the rollout package: rollout/ is not in git; copy the folder to the robot workstation).
  Its TASK.md describes the task.
STARTS: --difficulty (CHANGED, ADDED 2026-11-08) picks the bundle's start set: easy (default, <bundle>/starts.json, +-5 px / +-15 deg),
  medium (starts_medium.json, +-5 px / +-30 deg), hard (starts_full_test15.json, +-10 px / +-30 deg). Any other json: --starts <json>
  (not together with --difficulty). The level is logged per episode in episodes.jsonl ("difficulty"); a level other than easy writes to
  the run folder + "_<level>" by default.

AN EXPERIMENT
  1. n          pick a start pose (green outline in the camera window); place the real T on it -- while not running,
                the window shows how far the detected T is from that start pose ("T vs start")
  2. h          grippers to HOME (the start pose of every demo), 5 mm per cycle
  3. c          the policy runs; the episode is recorded (the collector's hdf5 + video) and stops by itself on success or at the cap
     s          stop early and save;  backspace  drop the episode;  q  quit
  Red outline = the target. A log line per episode goes to <output-dir>/episodes.jsonl.
  Saved per episode as pusht_bc_policy_aloha.py: episode_N.hdf5, videos/N/0.mp4, videos/N/annotated.mp4 (the "RL policy"
  window as it ran), policy_log/episode_N.npz.

usage (the iws env, from the repo root):
  python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt <model_step_N.pth> [--strategy max_q_min|base|standard]
         [--num-samples 16] [--difficulty easy|medium|hard | --starts <json>] [--bundle rollout/pusht]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data_collection"))   # same depth from both homes
from keyboard_control_aloha import (DIFFICULTY_RANGE, DIFFICULTY_STARTS, FREQUENCY, REPO, TOP_CAMERA_SERIAL, CommandPath,  # noqa: E402
                                    crop128, draw_task, goal_pose, load_bundle, make_env, put_text, read_robot,
                                    resolve_starts, step_towards, task_panel, wrist_world_xy)   # CHANGED (2026-11-08): + difficulty
from pusht_bc_policy_aloha import (BUNDLE, CAP, HOME_STEP_M, MIN_SAVE_STEPS, BCPolicy, BoxCheck,  # noqa: E402
                                   pose_as_goal, report_latency)
from rl.dice.rtc import ChunkExecutor, latency_summary, measure_latency                     # noqa: E402  (2026-10-15)
from interactive_world_sim.real_world.joint_effort import effort_summary, effort_text, read_effort   # noqa: E402
from rollout_safety import (SAFETY_JSON, SafetyMonitor, ask_key, confirm_stop_key, describe_error, discard_episode,  # noqa: E402
                            draw_boxes, is_stop_key, motor_errors, other_rollouts, recover_motors, HOLD_S,
                            shutdown_env,
                            sleep_until)   # CHANGED (2026-10-19 / 10-21): limits, stop pedal, motor faults


class RLPolicy(BCPolicy):
    """The DICE-RL policy of a checkpoint, behind BCPolicy's interface (observation / reset / sent are inherited unchanged)."""

    def __init__(self, ckpt: str, bundle: dict, device: str = "cuda:0", strategy: str = "max_q_min",
                 num_samples: int = 16, state_source: str = "last_command"):
        import hydra
        from omegaconf import OmegaConf
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        import rl.dice.evaluate_residual as ER
        self._residual_action = ER.residual_action
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        # this runner sends the policy's output to the robot as ABSOLUTE targets. A policy trained on increments
        # (rl/dice/delta_action.py: env.specific.delta_action in its cfg) outputs steps, not positions -- refuse it here
        # instead of driving the arms to wherever those numbers point.
        if OmegaConf.select(cfg, "env.specific.delta_action", default=None) is not None:
            raise SystemExit(f"{ckpt}: this policy acts in increments (env.specific.delta_action); the real-robot runner "
                             "executes absolute targets only")
        # CHANGED (2026-11-06, rollout branch): the checkpoint must belong to the bundle -- its frozen BC is the bundle's bc.pt and it
        # records the bundle BC's goal and units files -- and then the bundle's files are used (was: its recorded paths, looked up
        # in the repo / rollout/; a goal mismatch only warned)
        bp = bundle["path"] / "bc.pt"
        bc_sd = torch.load(bp, map_location="cpu", weights_only=False)["model"]
        msd = ck["model_state_dict"]
        if not all(torch.equal(msd["pretrained_flow_policy." + k], v) for k, v in bc_sd.items()):
            raise SystemExit(f"{ckpt}: its frozen BC is not the bundle's {bp} -- it was trained on another BC, refusing")
        bc_spec = OmegaConf.load(bundle["path"] / "bc_cfg.yaml").env.specific
        for key in ("goal", "policy_normalizer"):
            mine, theirs = OmegaConf.select(cfg.env.specific, key), OmegaConf.select(bc_spec, key)
            if str(mine) != str(theirs):
                raise SystemExit(f"{ckpt}: env.specific.{key} = {mine}, the bundle's BC was trained with {theirs} -- refusing")
        cfg.base_policy_path = str(bp)                                       # the RL model builds its frozen BC from this file
        self.model = hydra.utils.instantiate(cfg.model).to(device)          # = rl/dice/evaluate_residual.load_model
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.eval()
        self.step = int(ck.get("step", -1))
        self.epoch = self.step                                              # the field BCPolicy's callers print
        self.goal, self.norm, self.device = bundle["goal"], bundle["norm"], device   # CHANGED (2026-11-06, rollout branch)
        self.act_steps, self.state_source = int(cfg.act_steps), state_source
        self.strategy, self.num_samples = strategy, int(num_samples)
        from rl.dice.convert import t_template
        self._tpl = t_template(128)
        self.last_cmd_norm: np.ndarray | None = None
        # warm-up (CUDA / cuDNN) here, not in the first step of an episode; then the per-chunk latency, which must stay
        # well inside a 10 Hz cycle (a late command is dropped by RealAlohaEnv)
        # CHANGED (2026-10-15): the same warm-up + timing through rl/dice/rtc.measure_latency (20 timed calls, p95 too);
        # report_latency prints it in main, every episode record keeps it (infer_bench). Fewer --num-samples if slow.
        dummy = {"rgb": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(4, np.float32)}
        self.bench = measure_latency(self.act, dummy)
        self.latency_ms = self.bench["mean_ms"]

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        """-> (act_steps, 4) normalised commands: residual_action as rl/dice/evaluate_residual.eval_wm calls it."""
        traj = self._residual_action(self.model, {"rgb": obs["rgb"][None].astype(np.float32),
                                                  "state": np.asarray(obs["state"], np.float32)[None]},
                                     self.strategy, self.act_steps, self.step, self.num_samples, self.device)[0]
        return np.clip(np.asarray(traj[:self.act_steps], np.float64), -1.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="the DICE-RL checkpoint (model_step_N.pth); it must belong to the bundle's BC")
    ap.add_argument("--bundle", default=BUNDLE, help="the task bundle (normaliser, goal, calibration, HOME, BC, starts, TASK.md)")
    ap.add_argument("--difficulty", default=None, choices=list(DIFFICULTY_STARTS),
                    help="the start set (CHANGED, ADDED 2026-11-08): " + "; ".join(f"{k} = {v} ({DIFFICULTY_RANGE[k]})" for k, v in DIFFICULTY_STARTS.items())
                         + "; default easy")
    ap.add_argument("--starts", default=None, help="a starts json (home_m + draws[].T_start); default: <bundle>/starts.json (= --difficulty easy)")
    ap.add_argument("--strategy", default="max_q_min", choices=["max_q_min", "base", "standard"])
    ap.add_argument("--num-samples", type=int, default=16, help="noise samples per chunk for max_q_min (training: 16)")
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
    ap.add_argument("--cap", type=int, default=CAP, help="episode cap in steps")
    ap.add_argument("--no-early-stop", action="store_true", help="run to the cap; success is only logged")
    ap.add_argument("--camera-serial", default=TOP_CAMERA_SERIAL, help="the top camera's serial (the only one opened, camera_0)")
    ap.add_argument("--output-dir", "-o", default=None,
                    help="default data/real_rl_runs/<ckpt name> (model_step_N.pth: <its folder>_model_step_N; + _<strategy> unless max_q_min; "
                         "+ _<level> for medium / hard): one folder per policy and level, so a ckpt's starts can be finished over several sessions")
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
    starts = json.loads(starts_path.read_text())
    bundle["start_poses"] = [d["T_start"] for d in starts["draws"]]
    bundle["home_m"] = np.asarray(starts.get("home_m", bundle["home_m"]), np.float64)
    policy = RLPolicy(args.ckpt, bundle, args.device, strategy=args.strategy,          # CHANGED (2026-11-06, rollout branch)
                      num_samples=args.num_samples, state_source=args.state)
    check = BoxCheck(bundle["goal"])
    path = CommandPath(bundle["norm"])
    safety = SafetyMonitor(args.safety)                                         # CHANGED (ADDED 2026-10-19)
    print(safety.describe())
    home = safety.clip(bundle["home_m"])
    if not np.allclose(home, bundle["home_m"]):
        print(f"WARNING: HOME {np.round(bundle['home_m'], 3)} is outside the safety box; homing goes to {np.round(home, 3)}")
    if args.output_dir is None:
        # CHANGED (2026-11-07): the package's rl/on/ and rl/off/ share the file names model_step_N.pth -> prefix the run folder
        ck = Path(args.ckpt)
        name = f"{ck.parent.name}_{ck.stem}" if ck.stem.startswith("model_step_") else ck.stem
        args.output_dir = str(REPO / "data/real_rl_runs" / (name + ("" if args.strategy == "max_q_min" else f"_{args.strategy}")
                                                            + ("" if difficulty in ("easy", "custom") else f"_{difficulty}")))   # CHANGED (2026-11-08)
    ex = ChunkExecutor(policy.act_steps, args.rtc_exec or None, args.rtc_blend, args.rtc_mode)   # the execution schedule
    print(f"[exec] {ex.describe()}")
    report_latency(policy.bench, ex)                                              # CHANGED (ADDED 2026-10-15)
    out = Path(args.output_dir)
    (out / "policy_log").mkdir(parents=True, exist_ok=True)
    print(f"[rl] {args.ckpt} (step {policy.step}), strategy {args.strategy} x{args.num_samples}, {policy.latency_ms:.0f} ms/chunk, "
          f"state = {args.state}, cap {args.cap}, goal {np.round(goal_pose(bundle['goal']), 1)}, "
          f"difficulty {difficulty}" + (f" ({DIFFICULTY_RANGE[difficulty]})" if difficulty in DIFFICULTY_RANGE else "")
          + f", {len(bundle['start_poses'])} starts from {starts_path}")                       # CHANGED (2026-11-08)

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
        rec = dict(episode=ep, start_draw=draw_i, start_pose=bundle["start_poses"][draw_i], starts=str(starts_path), difficulty=difficulty, steps=step,
                   ended=ended, first_success_step=hit, min_box_dist=float(min((r["box_dist"] for r in rows), default=np.inf)),
                   t_vs_start_px=placed.get("pos_err"), t_vs_start_deg=placed.get("ang_err"),
                   ckpt=args.ckpt, rl_step=policy.step, strategy=args.strategy, num_samples=args.num_samples, state=args.state,
                   when=time.strftime("%Y-%m-%d %H:%M:%S"),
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

        lines = [f"episode {env.episode_id}  start pose {draw_i}  {status}  [{args.strategy}]"]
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
        cv2.imshow("RL policy (q quit)", vis)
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
