"""Teleoperated data collection on the bimanual YAM rig (ALOHA-style episodes).

    python scripts/data_collection/collect_real_yam.py -o data/yam/rope_routing_play

    # end-effector teleop, 12 conditions x 25 episodes, gripper held closed (rope collection v2)
    python scripts/data_collection/collect_real_yam.py -o data/yam/rope_v2 --ctrl ee \
        --per_condition 25 --swap_leaders
    (add --swap_leaders for crossed teleop: left handle -> right follower and vice versa)

Keys (global keyboard listener, any window):
    e          engage teleop (followers slowly sync to the leaders) / disengage
    c          start recording an episode (teleop must be engaged and synced). With --continuous
               the next episode starts right after each auto-save, until 's' / e-stop / target
    s          stop recording and save the episode (also ends continuous recording)
    SPACE      EMERGENCY STOP: followers go compliant (gravity comp), the episode being
               recorded is DELETED, teleop is latched off until a reboot ('r')
    r          reboot the arms: park leaders + followers at rest, release the motors,
               reconnect. Use after an e-stop or a fault. Needs a second 'r' within 5 s:
               HOLD BOTH FOLLOWER ARMS before confirming, hands off the leader handles.
    BACKSPACE  twice within 2 s: delete the last saved episode
    g          lock / unlock both follower grippers closed (grasp the rope, then lock; recording
               with --ctrl ee needs the lock, and it cannot be released while recording)
    n / p      next / previous collection condition (--per_condition): rope layout x gripper mode
    f          toggle the live window between fullscreen and a normal window (--fullscreen starts
               in fullscreen)
    q          quit (the episode being recorded is discarded; arms are parked). Needs a
               second 'q' within 5 s: HOLD BOTH FOLLOWER ARMS before confirming.

An episode auto-saves after --total_steps steps (default 200 = 20 s at 10 Hz).

--ctrl ee (Yixuan's bimanual_rope on YAM, see rig.EEControl): each follower tracks only the
xyz of its handle, clipped to a box that is mirror-symmetric between the arms, speed limited
(10 cm/s), at a fixed gripper orientation. The recorded ``action`` is then 6-dim: the commanded
grasp_site xyz of [right, left] in the task frame. The scene view shows the clip boxes
(red = right arm, blue = left arm) and the commanded points.
A motor fault, CAN loss or a follower that cannot track its command triggers the
e-stop automatically. Every event goes to <output_dir>/session_log.jsonl.
"""

import glob
import json
import os
import shutil
import socket
import subprocess
import time
from dataclasses import asdict
from multiprocessing.managers import SharedMemoryManager
from typing import Dict, List, Optional

import click
import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from interactive_world_sim.real_world.yam.arm_pair import ArmPair, Mode, Status
from interactive_world_sim.real_world.yam.episode_writer import EpisodeWriter
from interactive_world_sim.real_world.yam.geometry import FollowerFK, calib_path, inv_T, load_calibration
from interactive_world_sim.real_world.yam.rig import CONDITIONS, SIDES, RigConfig
from interactive_world_sim.real_world.yam.scene_tools import ClampChecker, clamp_drift_mm, draw_box, draw_point
from interactive_world_sim.utils.keystroke_counter import Key, KeyCode, KeystrokeCounter

IMG_W, IMG_H = 640, 480


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _git_commit(repo: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _git_dirty(repo: str) -> bool:
    try:
        return bool(subprocess.check_output(["git", "-C", repo, "status", "--porcelain"], text=True).strip())
    except Exception:  # noqa: BLE001
        return False


def _i2rt_commit() -> str:
    import i2rt

    return _git_commit(os.path.dirname(os.path.dirname(os.path.abspath(i2rt.__file__))))


class FakeCameras:
    """Stand-in for MultiRealsense when testing without cameras."""

    def __init__(self, n: int) -> None:
        self.n_cameras = n

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def start_recording(self, video_path: List[str], start_time: float) -> None: ...
    def stop_recording(self) -> None: ...

    def get_intrinsics(self) -> np.ndarray:
        return np.tile(np.array([[600.0, 0, IMG_W / 2], [0, 600, IMG_H / 2], [0, 0, 1]]), (self.n_cameras, 1, 1))

    def get(self, k: int = 1) -> Dict[int, Dict[str, np.ndarray]]:
        now = time.time()
        return {i: {"color": np.zeros((1, IMG_H, IMG_W, 3), np.uint8), "timestamp": np.array([now])}
                for i in range(self.n_cameras)}


class Collector:
    def __init__(self, output_dir: str, frequency: float, total_steps: int, task: str, sim: bool,
                 no_cameras: bool, bilateral_kp: float, min_free_gb: float, operator: str = "",
                 instruction: str = "", notes: str = "", swap_leaders: bool = False,
                 continuous: bool = False, target_minutes: float = 0.0, ctrl: str = "joint",
                 per_condition: int = 0, scene_only: bool = False, fullscreen: bool = False) -> None:
        self.rig = RigConfig()
        if ctrl not in ("joint", "ee"):
            raise ValueError(f"ctrl must be 'joint' or 'ee', got {ctrl!r}")
        self.ctrl = ctrl
        self.ee = self.rig.ee if ctrl == "ee" else None
        self.per_condition = per_condition
        self.fullscreen = fullscreen
        self._window_made = False
        if scene_only:
            for arm in self.rig.arms.values():
                arm.wrist_camera_serial = None
        # Continuous mode: after 'c', episodes follow each other without key presses until 's',
        # an e-stop, a quit or target_minutes of saved data in this output dir.
        self.continuous = continuous
        self.target_minutes = target_minutes
        self.chain_active = False
        self._last_clamp: Optional[Dict] = None
        self.swap_leaders = swap_leaders
        if swap_leaders:
            # Crossed teleop: the left handle drives the right follower and vice versa. Data stays
            # keyed by the follower side; the action of a side is the handle that drove it.
            r, l = self.rig.arms["right"], self.rig.arms["left"]
            r.leader_channel, l.leader_channel = l.leader_channel, r.leader_channel
            print(f"CROSSED TELEOP: right follower <- {r.leader_channel}, left follower <- {l.leader_channel}")
        self.dt = 1.0 / frequency
        self.total_steps = total_steps
        self.sim = sim
        self.bilateral_kp = bilateral_kp
        self.min_free_gb = min_free_gb
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # -------- calibration
        self.calib = load_calibration(self.rig.calib_dir)
        self.serials = self.rig.camera_serials()
        self.cam_names = self.rig.camera_names()
        self.world_T_base = {s: np.eye(4) for s in SIDES}
        self.ee_T_cam: Dict[str, np.ndarray] = {}
        self.world_T_cam: Dict[str, np.ndarray] = {}
        if self.calib is None:
            print("WARNING: no calibration found, recording identity extrinsics (calibrated=False).")
        else:
            self.world_T_base.update(self.calib["world_T_base"])
            self.ee_T_cam = self.calib["ee_T_cam"]
            self.world_T_cam = self.calib["world_T_cam"]
            missing = [s for s in SIDES if s not in self.calib["world_T_base"]]
            missing += [n for n in self.cam_names if n.startswith("wrist_") and n[6:] not in self.ee_T_cam]
            missing += [s for s in self.rig.scene_camera_serials if s not in self.world_T_cam]
            if missing:
                print(f"WARNING: calibration incomplete, identity used for: {missing}")
        self.calibrated = self.calib is not None
        self.fk = FollowerFK(self.rig.follower_arm_type, self.rig.follower_gripper_type)
        # Task frame (EE teleop actions) in the world: through the left base, whose hand-eye
        # calibration is the good one (the right one is coarse, see STATUS.md).
        self.world_T_task = np.eye(4)
        if self.ee is not None:
            self.world_T_task = self.world_T_base["left"] @ inv_T(self.ee.task_T_base("left"))

        # -------- cameras
        self.shm = SharedMemoryManager()
        self.shm.start()
        if no_cameras:
            self.cams = FakeCameras(len(self.serials))
        else:
            from interactive_world_sim.real_world.multi_realsense import MultiRealsense
            from interactive_world_sim.utils.cv2_util import get_image_transform

            color_tf = get_image_transform(input_res=(IMG_W, IMG_H), output_res=(IMG_W, IMG_H), bgr_to_rgb=True)

            def transform(data: Dict) -> Dict:
                data["color"] = color_tf(data["color"])
                return data

            from interactive_world_sim.real_world.video_recorder import VideoRecorder

            # Pass recorders explicitly: SingleRealsense's default (VideoRecorder.create_h264)
            # does not exist in this repo's VideoRecorder. Raw frames are BGR (no recording transform).
            self.cams = MultiRealsense(
                serial_numbers=self.serials, shm_manager=self.shm, resolution=(IMG_W, IMG_H),
                capture_fps=30, put_downsample=False, enable_depth=False, transform=transform,
                video_recorder=[VideoRecorder(fps=30, codec="mp4v", input_pix_fmt="bgr24")
                                for _ in self.serials],
                get_max_k=30, verbose=False,
            )
        self.cams.start()
        self.intrinsics = self.cams.get_intrinsics()
        dist = ([c.get_dist_coeff().tolist() for c in self.cams.cameras.values()]
                if hasattr(self.cams, "cameras") else [[0.0] * 5] * len(self.serials))

        # -------- writer: rig / session metadata as root attrs of every episode file
        calib_json = ""
        if self.calib is not None:
            with open(calib_path(self.rig.calib_dir)) as f:
                calib_json = f.read()
        self.session_id = time.strftime("%Y%m%d-%H%M%S")
        self.writer = EpisodeWriter(output_dir, root_attrs={
            "sim": bool(sim),
            "robot": "yam_bimanual",
            "task": task,
            "instruction": instruction,
            "operator": operator,
            "notes": notes,
            "session_id": self.session_id,
            "host": socket.gethostname(),
            "sides": SIDES,
            "frequency": frequency,
            "total_steps": total_steps,
            "camera_names": self.cam_names,
            "camera_serials": self.serials,
            "camera_resolution": [IMG_W, IMG_H],
            "camera_dist_coeffs": dist,
            "calibrated": self.calibrated,
            "calibration": calib_json,
            "rig": asdict(self.rig),
            "follower_arm_type": self.rig.follower_arm_type,
            "follower_gripper_type": self.rig.follower_gripper_type,
            "leader_arm_type": self.rig.leader_arm_type,
            "leader_gripper_type": self.rig.leader_gripper_type,
            "bilateral_kp": bilateral_kp,
            "swap_leaders": bool(swap_leaders),
            "leader_channels": {s: self.rig.arms[s].leader_channel for s in SIDES},
            "git_commit": _git_commit(REPO),
            "git_dirty": _git_dirty(REPO),
            "i2rt_commit": _i2rt_commit(),
            "image_format": "RGB uint8",
            "extrinsics_convention": "cam_T_world (world = calibration board frame)",
            "ee_pos_convention": "per arm xyz + euler sxyz + gripper, in the right (first) arm's base frame (as ALOHA)",
            "full_joint_pos_convention": "per arm 6 joints + 2 finger slide joints [m]",
            "joint_pos_convention": "per arm 6 joints [rad] + gripper (0=closed, 1=open)",
            "action_convention": (
                "ctrl ee: commanded grasp_site xyz [m] of [right, left] in the task frame (6)"
                if self.ee is not None else
                "leader joints + teaching-handle trigger, same layout as joint_pos"),
            "ctrl_mode": ctrl,
            "task_frame": ("origin midway between the two arm bases on the table surface; x forward to "
                           "the workspace, y toward the right arm, z up (height above the table); "
                           "right base at y = +sep/2"),
            "table_z_local": (dict(self.ee.table_z_local) if self.ee is not None else {}),
            "world_T_task": self.world_T_task.tolist(),
            "ee_handle_relative": (bool(self.ee.handle_relative) if self.ee is not None else False),
            "ee_box_task": ({s: self.ee.box_task(s).tolist() for s in SIDES} if self.ee is not None else {}),
            "ee_orientation": ({s: {"pitch_deg": self.ee.pitch_deg, "yaw_deg": self.ee.yaw_deg(s),
                                    "roll_deg": self.ee.roll_deg[s],
                                    "convention": "rig.EEControl.ee_rotation, arm base frame"}
                                for s in SIDES} if self.ee is not None else {}),
            "joint_action_convention": "leader joints + teaching-handle trigger (raw handle), as joint_pos",
            "per_condition": per_condition,
            "conditions": CONDITIONS,
        })

        # -------- 12 collection conditions (counts resume from the episodes already on disk)
        self.cond_counts = self._count_conditions()
        self.cond_idx = self._next_open_condition(0)
        self._ep_attrs: Dict[str, object] = {}

        # -------- clamp check (scene camera, every episode start)
        self.clamps = None
        self.clamp_baseline = None
        ref_path = os.path.join(self.rig.calib_dir, self.rig.clamp_ref_image)
        scene_serial = self.rig.scene_camera_serials[0]
        if self.calibrated and scene_serial in self.world_T_cam and os.path.exists(ref_path) and not no_cameras:
            ref = cv2.cvtColor(cv2.imread(ref_path), cv2.COLOR_BGR2RGB)
            self.clamps = ClampChecker(ref, self.rig.clamp_ref_boxes, self.intrinsics[0],
                                       np.asarray(self.world_T_cam[scene_serial]), self.world_T_task,
                                       self.calib["table"]["table_z_world_m"])

        # -------- arms
        self.pairs: Dict[str, ArmPair] = {}
        self.n_estops = 0
        self.estop_latched = False
        self.estop_reason = ""
        self._start_arms()

        self.keys = KeystrokeCounter()
        self.keys.start()
        self._last_backspace = 0.0
        self._pending_confirm: Dict[str, float] = {}
        self.saved_minutes = self.writer.total_saved_minutes()
        self.status_line = "ready: press 'e' to engage teleop"

    # ------------------------------------------------------------------ arms
    def _start_arms(self) -> None:
        for side in SIDES:
            pair = ArmPair(self.rig.arms[side], self.rig, sim=self.sim, bilateral_kp=self.bilateral_kp,
                           ee=self.ee, max_joint_vel=2.0 if self.ee is not None else 4.0)
            pair.start()
            self.pairs[side] = pair
        for side, pair in self.pairs.items():
            ok = pair.wait_ready(timeout=30.0)
            for m in pair.messages():
                print(m)
            if not ok:
                self._estop(f"{side} arm pair failed to start (status {pair.status.name})")

    def _stop_arms(self, park: bool = True) -> None:
        for pair in self.pairs.values():
            pair.stop(park=park)
        for pair in self.pairs.values():
            for m in pair.messages():
                print(m)
        self.pairs = {}

    def _estop(self, reason: str) -> None:
        for pair in self.pairs.values():
            pair.set_mode(Mode.ESTOP)
        if self.writer.recording:
            self.cams.stop_recording()
            self.writer.discard(f"estop: {reason}")
            print(f"Episode {self.writer.episode_id} DELETED (e-stop).")
        if self.chain_active:
            self.chain_active = False
            print("Continuous recording stopped (e-stop).")
        if not self.estop_latched:
            self.n_estops += 1
            self.writer.log_event(event="estop", reason=reason)
        self.estop_latched = True
        self.estop_reason = reason
        self.status_line = f"E-STOP: {reason} -> fix it, then 'r' to reboot"
        print("\n" + "!" * 70 + f"\nE-STOP: {reason}\nFollowers are compliant. Fix the problem, "
              "then press 'r' to reboot the arms.\n" + "!" * 70)

    def _reboot(self) -> None:
        if self.writer.recording:
            self.cams.stop_recording()
            self.writer.discard("reboot")
        print("REBOOT: arms move to rest in 3 s, keep holding the followers ...")
        time.sleep(3.0)
        self._stop_arms(park=True)
        time.sleep(1.0)
        self._start_arms()
        if all(p.status == Status.READY for p in self.pairs.values()):
            self.estop_latched = False
            self.estop_reason = ""
            self.status_line = "rebooted: press 'e' to engage teleop"
            self.writer.log_event(event="reboot", ok=True)
            print("Reboot done.")
        else:
            self.writer.log_event(event="reboot", ok=False)

    def _check_arms(self, states: Dict[str, Dict[str, np.ndarray]]) -> None:
        for side, pair in self.pairs.items():
            for m in pair.messages():
                print(m)
            if self.estop_latched:
                continue
            if not pair.alive:
                self._estop(f"{side} arm process died")
            elif pair.status == Status.FAULT:
                self._estop(f"{side} arm fault")
            elif pair.status == Status.READY and time.time() - states[side]["timestamp"][0] > 0.2:
                self._estop(f"{side} arm state is stale (control loop stuck?)")

    # -------------------------------------------------------------- recording
    def _teleop_synced(self, states: Dict[str, Dict[str, np.ndarray]]) -> bool:
        return all(p.mode == Mode.TELEOP for p in self.pairs.values()) and all(
            states[s]["synced"][0] > 0.5 for s in SIDES
        )

    def _free_gb(self) -> float:
        return shutil.disk_usage(self.output_dir).free / 1e9

    def _episode_gb(self) -> float:
        return self.total_steps * len(self.serials) * IMG_W * IMG_H * 3 / 1e9

    # ------------------------------------------------------------- conditions
    def _count_conditions(self) -> Dict[str, int]:
        counts = {c: 0 for c in CONDITIONS}
        for p in glob.glob(os.path.join(self.output_dir, "episode_*.hdf5")):
            try:
                with h5py.File(p, "r") as f:
                    c = f.attrs.get("condition")
                if c in counts:
                    counts[c] += 1
            except OSError:
                pass
        return counts

    def _next_open_condition(self, start: int) -> int:
        """First condition from ``start`` (wrapping) still below its quota; ``start`` if none."""
        if self.per_condition <= 0:
            return start
        for k in range(len(CONDITIONS)):
            i = (start + k) % len(CONDITIONS)
            if self.cond_counts[CONDITIONS[i]] < self.per_condition:
                return i
        return start

    def _all_conditions_done(self) -> bool:
        return self.per_condition > 0 and all(v >= self.per_condition for v in self.cond_counts.values())

    def _start_episode(self, states: Dict[str, Dict[str, np.ndarray]]) -> None:
        if self.per_condition > 0 and self._all_conditions_done():
            print(f"All {len(CONDITIONS)} conditions have {self.per_condition} episodes.")
            self.status_line = "ALL CONDITIONS DONE"
            return
        if self.ee is not None and not all(p.grip_locked for p in self.pairs.values()):
            print("Grasp the rope, then lock the grippers ('g') before recording.")
            self.status_line = "lock the grippers ('g') first"
            return
        if self.estop_latched:
            print("E-stop latched: reboot ('r') first.")
            return
        if not self._teleop_synced(states):
            print("Engage teleop ('e') and wait for the sync before recording.")
            return
        free = self._free_gb()
        if free - self._episode_gb() < self.min_free_gb:
            print(f"Not enough disk space: {free:.0f} GB free, keeping {self.min_free_gb:.0f} GB reserve.")
            return
        if self.target_minutes > 0 and self.saved_minutes >= self.target_minutes:
            print(f"Target of {self.target_minutes:g} min reached ({self.saved_minutes:.1f} min saved).")
            self.chain_active = False
            self.status_line = f"TARGET REACHED: {self.saved_minutes:.1f} min"
            return
        cond = CONDITIONS[self.cond_idx]
        self._ep_attrs = {"condition": cond, "condition_index": self.cond_idx,
                          "rope_layout": cond.split("/")[0], "gripper_mode": cond.split("/")[1],
                          "gripper_mode_order": "right-left"} if self.per_condition > 0 else {}
        if self.clamps is not None and self.chain_active and self._last_clamp is not None:
            # chained episode: the arms and the rope cover the clamps and the template match would
            # stall the loop between two back-to-back episodes; keep the operator-start result
            self._ep_attrs.update({**self._last_clamp, "clamp_check_from_chain_start": True})
        elif self.clamps is not None:
            frame = self.cams.get(k=1)[0]["color"][-1]
            chk = self.clamps.check(frame)
            if self.clamp_baseline is None:
                self.clamp_baseline = chk
            drift = clamp_drift_mm(chk, self.clamp_baseline)
            self._last_clamp = {"clamp_check": chk, "clamp_drift_mm": drift}
            self._ep_attrs.update(self._last_clamp)
            if max(drift) > 5.0 or min(c["score"] for c in chk) < 0.5:
                print(f"WARNING: clamp check: drift {np.round(drift, 1)} mm since the first episode, "
                      f"match scores {[round(c['score'], 2) for c in chk]}")
        self.writer.start()
        vdir = self.writer.video_dir()
        os.makedirs(vdir, exist_ok=True)
        self.cams.start_recording([os.path.join(vdir, f"{i}.mp4") for i in range(len(self.serials))],
                                  start_time=time.time())
        self.status_line = f"RECORDING episode {self.writer.episode_id}"
        print(f"Recording episode {self.writer.episode_id} ...")

    def _save_episode(self) -> None:
        self.cams.stop_recording()
        eid = self.writer.episode_id
        steps = self.writer.n_steps
        attrs = {"estops_this_session": self.n_estops, **self._ep_attrs}
        path = self.writer.save(episode_attrs=attrs)
        if path is None:
            print("Empty episode, nothing saved.")
            return
        cond_done = ""
        if self.per_condition > 0 and "condition" in self._ep_attrs:
            c = self._ep_attrs["condition"]
            self.cond_counts[c] += 1
            if self.cond_counts[c] >= self.per_condition:
                nxt = self._next_open_condition(self.cond_idx)
                if nxt != self.cond_idx:
                    print(f"Condition {c} done ({self.per_condition}). NEXT: {CONDITIONS[nxt]}")
                self.cond_idx = nxt
                self.chain_active = False  # the scene must be set up for the next condition
                cond_done = c
        self.saved_minutes += steps * self.dt / 60.0
        self.status_line = f"saved episode {eid} ({steps} steps)"
        if cond_done:
            self.status_line = (f"{cond_done} DONE. Set up {CONDITIONS[self.cond_idx]}, then press 'c'"
                                if not self._all_conditions_done() else "ALL CONDITIONS DONE")
        print(f"Saved {path} ({steps} steps). Total recorded: {self.saved_minutes:.1f} min")

    def _make_step(self, states: Dict[str, Dict[str, np.ndarray]], frames: Dict) -> Dict[str, np.ndarray]:
        now = time.time()
        step: Dict[str, np.ndarray] = {"timestamp": np.array(now)}
        cat = lambda key: np.concatenate([states[s][key] for s in SIDES])  # noqa: E731
        step["joint_action"] = cat("leader_pos")
        if self.ee is not None:
            task = lambda key: np.concatenate([self.ee.local_to_task(s, states[s][key]) for s in SIDES])  # noqa: E731
            step["action"] = task("ee_target")
            step["obs/ee_leader_task"] = task("ee_leader")
            step["obs/ee_actual_task"] = task("ee_actual")
            step["obs/ik_err"] = cat("ik_err")
            step["obs/ee_handle_offset"] = cat("ee_offset")
        else:
            step["action"] = step["joint_action"]
        step["obs/joint_pos"] = cat("follower_pos")
        step["obs/full_joint_pos"] = np.concatenate([self.fk.full_joint_pos(states[s]["follower_pos"]) for s in SIDES])
        step["obs/joint_vel"] = cat("follower_vel")
        step["obs/joint_eff"] = cat("follower_eff")
        step["obs/follower_cmd"] = cat("follower_cmd")
        base_T_ee = {s: self.fk.base_T_ee(states[s]["follower_pos"]) for s in SIDES}
        step["obs/ee_pose"] = np.stack([self.world_T_base[s] @ base_T_ee[s] for s in SIDES])
        # ALOHA's ee_pos: xyz + euler sxyz + gripper per arm, in the first arm's base frame.
        base0_T_world = inv_T(self.world_T_base[SIDES[0]])
        ee_pos = []
        for k, s in enumerate(SIDES):
            T = base0_T_world @ step["obs/ee_pose"][k]
            ee_pos.append(np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("xyz"),
                                          states[s]["follower_pos"][6:7]]))
        step["obs/ee_pos"] = np.concatenate(ee_pos)
        step["obs/world_t_robot_base"] = np.stack([self.world_T_base[s] for s in SIDES])
        for i, name in enumerate(self.cam_names):
            if name.startswith("wrist_"):
                side = name[len("wrist_"):]
                world_T_c = self.world_T_base[side] @ base_T_ee[side] @ self.ee_T_cam.get(side, np.eye(4))
            else:
                world_T_c = self.world_T_cam.get(self.serials[i], np.eye(4))
            pre = f"obs/images/camera_{i}"
            step[f"{pre}_color"] = frames[i]["color"][-1]
            step[f"{pre}_timestamp"] = np.array(frames[i]["timestamp"][-1])
            step[f"{pre}_intrinsics"] = self.intrinsics[i]
            step[f"{pre}_extrinsics"] = inv_T(world_T_c)
        return step

    # ------------------------------------------------------------------ keys
    def _handle_keys(self, states: Dict[str, Dict[str, np.ndarray]]) -> bool:
        """Returns False to quit."""
        for k in self.keys.get_press_events():
            if k == Key.space:
                self._estop("operator e-stop (SPACE)")
            elif k == KeyCode(char="r"):
                if self._confirmed("r", "reboot"):
                    self._reboot()
            elif k == KeyCode(char="e"):
                if self.estop_latched:
                    print("E-stop latched: reboot ('r') first.")
                elif self.writer.recording:
                    print("Recording: stop ('s') before disengaging.")
                elif all(p.mode == Mode.TELEOP for p in self.pairs.values()):
                    for p in self.pairs.values():
                        p.set_mode(Mode.IDLE)
                    self.status_line = "teleop off"
                else:
                    for p in self.pairs.values():
                        p.set_mode(Mode.TELEOP)
                    self.status_line = "teleop: syncing followers to leaders ..."
            elif k == KeyCode(char="c"):
                if not self.writer.recording:
                    self._start_episode(states)
                    self.chain_active = self.continuous and self.writer.recording
            elif k == KeyCode(char="s"):
                stopped_chain = self.chain_active
                self.chain_active = False
                if self.writer.recording:
                    self._save_episode()
                if stopped_chain:
                    print("Continuous recording stopped ('s').")
                    self.status_line += " | continuous recording stopped"
            elif k == KeyCode(char="g"):
                locked = all(p.grip_locked for p in self.pairs.values())
                if locked and self.writer.recording:
                    print("Recording: the grippers stay locked until the episode ends.")
                else:
                    for p in self.pairs.values():
                        p.set_grip_lock(not locked)
                    self.status_line = "grippers LOCKED closed" if not locked else "grippers follow the triggers"
                    print(self.status_line)
            elif k in (KeyCode(char="n"), KeyCode(char="p")):
                if self.writer.recording:
                    print("Recording: change the condition between episodes.")
                elif self.per_condition > 0:
                    self.cond_idx = (self.cond_idx + (1 if k == KeyCode(char="n") else -1)) % len(CONDITIONS)
                    self.status_line = f"condition -> {CONDITIONS[self.cond_idx]}"
            elif k == Key.backspace:
                now = time.time()
                if now - self._last_backspace < 2.0:
                    eid = self.writer.delete_last_saved()
                    self._last_backspace = 0.0
                    if eid is not None:
                        self.saved_minutes = self.writer.total_saved_minutes()
                        self.cond_counts = self._count_conditions()
                    self.status_line = (f"deleted episode {eid}" if eid is not None
                                        else "nothing saved this session to delete")
                    print(self.status_line)
                else:
                    self._last_backspace = now
                    print("Press BACKSPACE again within 2 s to delete the last saved episode.")
            elif k == KeyCode(char="f"):
                self.fullscreen = not self.fullscreen
                self._apply_fullscreen()
            elif k == KeyCode(char="q"):
                if self._confirmed("q", "quit and park"):
                    return False
        return True

    def _confirmed(self, key: str, what: str, window: float = 5.0) -> bool:
        """Arm-moving actions need the key twice: the operator must hold the followers first."""
        now = time.time()
        if now - self._pending_confirm.get(key, 0.0) < window:
            self._pending_confirm.pop(key)
            return True
        self._pending_confirm[key] = now
        self.status_line = f"{what}: HOLD BOTH FOLLOWERS, then press '{key}' again within {window:.0f} s"
        print("\n" + "=" * 70 + f"\n{self.status_line}\n(hands off the leader handles)\n" + "=" * 70)
        return False

    # ------------------------------------------------------------------- vis
    WINDOW = "yam collection"

    def _apply_fullscreen(self) -> None:
        if self._window_made:
            cv2.setWindowProperty(self.WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    def _show(self, frames: Dict, states: Dict[str, Dict[str, np.ndarray]]) -> None:
        tiles = []
        scale = 1.0 if len(self.cam_names) == 1 else 0.5  # a single camera is shown at full size
        for i, name in enumerate(self.cam_names):
            img = cv2.cvtColor(frames[i]["color"][-1], cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (int(IMG_W * scale), int(IMG_H * scale)))
            if i == 0 and self.ee is not None and self.calibrated:
                cam_T_world = inv_T(np.asarray(self.world_T_cam.get(self.serials[0], np.eye(4))))
                for s, col in (("right", (60, 60, 255)), ("left", (255, 140, 60))):
                    lo, hi = self.ee.box_task(s)
                    draw_box(img, self.intrinsics[0], cam_T_world, self.world_T_task, lo, hi, col, scale)
                    if s in states and self.pairs.get(s) is not None and self.pairs[s].mode == Mode.TELEOP:
                        draw_point(img, self.intrinsics[0], cam_T_world, self.world_T_task,
                                   self.ee.local_to_task(s, states[s]["ee_target"]), col, scale)
            cv2.putText(img, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(img)
        canvas = np.concatenate(tiles, axis=1)
        if canvas.shape[1] < 960:  # keep the status bar wide enough for its text
            pad = 960 - canvas.shape[1]
            canvas = cv2.copyMakeBorder(canvas, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT)
        bar = np.zeros((118, canvas.shape[1], 3), np.uint8)
        if self.estop_latched:
            bar[:] = (0, 0, 160)
        elif self.writer.recording:
            bar[:] = (0, 90, 0)
        arms = "  ".join(
            f"{s}:{self.pairs[s].mode.name if s in self.pairs else '-'}"
            f"{'(synced)' if s in states and states[s]['synced'][0] > 0.5 else ''}"
            for s in SIDES
        )
        rec = (f"{'CONT ' if self.chain_active else ''}REC ep {self.writer.episode_id} "
               f"step {self.writer.n_steps}/{self.total_steps}"
               if self.writer.recording else f"next ep {self.writer.episode_id}")
        lines = [f"{rec}   total {self.saved_minutes:.1f} min   free {self._free_gb():.0f} GB",
                 arms + self._clip_flags(states), self._condition_line(), self.status_line]
        for j, line in enumerate(lines):
            cv2.putText(bar, line, (10, 25 + 27 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        view = np.concatenate([canvas, bar], axis=0)
        if not self._window_made:  # resizable window, so fullscreen scales the view up
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.WINDOW, view.shape[1], view.shape[0])
            self._window_made = True
            self._apply_fullscreen()
        cv2.imshow(self.WINDOW, view)
        cv2.pollKey()

    def _clip_flags(self, states: Dict[str, Dict[str, np.ndarray]]) -> str:
        """Which handle targets are outside the clip box (the follower stops at the wall)."""
        if self.ee is None:
            return ""
        out = []
        for s in SIDES:
            if s not in states or self.pairs.get(s) is None or self.pairs[s].mode != Mode.TELEOP:
                continue
            lo, hi = self.ee.box_local(s)
            p = states[s]["ee_leader"]
            axes = [f"{ax}{'-' if p[j] < lo[j] - 0.005 else '+'}" for j, ax in enumerate("xyz")
                    if p[j] < lo[j] - 0.005 or p[j] > hi[j] + 0.005]
            if axes:
                out.append(f"{s[0].upper()}:CLIP {''.join(axes)}")
        return ("   " + " ".join(out)) if out else ""

    def _condition_line(self) -> str:
        grip = "LOCKED" if self.pairs and all(p.grip_locked for p in self.pairs.values()) else "free"
        if self.per_condition <= 0:
            return f"grippers {grip}"
        c = CONDITIONS[self.cond_idx]
        done = sum(self.cond_counts.values())
        return (f"COND {self.cond_idx + 1}/12 {c} [{self.cond_counts[c]}/{self.per_condition}]  "
                f"all {done}/{self.per_condition * len(CONDITIONS)}   grippers {grip}")

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        print(__doc__)
        print(f"Episode size ~{self._episode_gb():.2f} GB, {self._free_gb():.0f} GB free.")
        running = True
        while running:
            t0 = time.monotonic()
            states = {s: p.get_state() for s, p in self.pairs.items()}
            self._check_arms(states)
            running = self._handle_keys(states)
            frames = self.cams.get(k=1)

            if self.writer.recording and len(states) == len(SIDES):
                stale = [n for i, n in enumerate(self.cam_names)
                         if time.time() - frames[i]["timestamp"][-1] > 0.25]
                if stale:
                    print(f"WARNING: stale camera frame from {stale}")
                self.writer.add(self._make_step(states, frames))
                if self.writer.n_steps >= self.total_steps:
                    self._save_episode()
                    if self.chain_active:
                        self._start_episode(states)
                        self.chain_active = self.writer.recording

            self._show(frames, states)
            elapsed = time.monotonic() - t0
            if elapsed > self.dt * 1.2 and self.writer.recording:
                print(f"WARNING: loop took {elapsed * 1000:.0f} ms (target {self.dt * 1000:.0f} ms)")
            time.sleep(max(0.0, self.dt - elapsed))

    def close(self) -> None:
        if self.writer.recording:
            self.cams.stop_recording()
            self.writer.discard("quit")
        print("Parking arms (hold the followers) ...")
        self._stop_arms(park=True)
        self.keys.stop()
        self.cams.stop()
        cv2.destroyAllWindows()
        self.shm.shutdown()


@click.command()
@click.option("--output_dir", "-o", required=True, help="Directory for episode_*.hdf5.")
@click.option("--frequency", "-f", default=10.0, type=float, help="Recording / control-loop Hz.")
@click.option("--total_steps", "-ts", default=200, type=int, help="Steps per episode (auto-save).")
@click.option("--task", default="rope_routing_play", help="Task name stored in the file attrs.")
@click.option("--sim", is_flag=True, help="Simulated arms (i2rt SimRobot): test without hardware.")
@click.option("--no_cameras", is_flag=True, help="Black images instead of the RealSense cameras.")
@click.option("--bilateral_kp", default=0.0, type=float, help="Force feedback to the leader (0 = off).")
@click.option("--min_free_gb", default=30.0, type=float, help="Refuse to record below this free space.")
@click.option("--operator", default="", help="Who teleoperates (stored in the file attrs).")
@click.option("--instruction", default="route the rope through the fixtures (play data)",
              help="Language description of the task (stored in the file attrs).")
@click.option("--notes", default="", help="Free text for this session (scene setup, rope used, ...).")
@click.option("--ctrl", type=click.Choice(["joint", "ee"]), default="joint",
              help="joint: followers copy the handle joints. ee: xyz-only EE teleop (rig.EEControl).")
@click.option("--per_condition", default=0, type=int,
              help="Episodes per condition (12 = 3 rope layouts x 4 gripper modes); 0 = no conditions.")
@click.option("--scene_only", is_flag=True, help="Record only the scene camera (no wrist cameras).")
@click.option("--fullscreen", is_flag=True, help="Start the live window in fullscreen ('f' toggles).")
@click.option("--continuous", is_flag=True,
              help="After 'c', record episodes back to back until 's', an e-stop or --target_minutes.")
@click.option("--target_minutes", default=0.0, type=float,
              help="Stop continuous recording once this many minutes are saved in -o (0 = no limit).")
@click.option("--swap_leaders", is_flag=True,
              help="Crossed teleop: left handle drives the right follower, right handle the left one.")
def main(output_dir: str, frequency: float, total_steps: int, task: str, sim: bool, no_cameras: bool,
         bilateral_kp: float, min_free_gb: float, operator: str, instruction: str, notes: str,
         swap_leaders: bool, continuous: bool, target_minutes: float, ctrl: str, per_condition: int,
         scene_only: bool, fullscreen: bool) -> None:
    collector = Collector(output_dir, frequency, total_steps, task, sim, no_cameras, bilateral_kp,
                          min_free_gb, operator, instruction, notes, swap_leaders, continuous,
                          target_minutes, ctrl, per_condition, scene_only, fullscreen)
    try:
        collector.run()
    finally:
        collector.close()


if __name__ == "__main__":
    main()
