"""Buffers one YAM episode in memory and writes it as an ALOHA-layout hdf5.

File ``episode_<id>.hdf5`` (T steps at the control frequency, arms in SIDES order):

    timestamp                       (T,)            wall time of the step
    action, joint_action            (T, 14)         leader joints + handle (the teleop command)
    obs/joint_pos                   (T, 14)         follower joints + gripper (gripper 0=closed, 1=open)
    obs/full_joint_pos              (T, 16)         follower joints + 2 finger slide joints [m] (as ALOHA)
    obs/ee_pos                      (T, 14)         xyz + euler sxyz + gripper, first arm base frame (as ALOHA)
    obs/joint_vel, joint_eff        (T, 14)         follower velocity / effort
    obs/follower_cmd                (T, 14)         rate-limited command actually sent to the follower
    obs/ee_pose                     (T, 2, 4, 4)    world_T_ee (grasp_site) per arm
    obs/world_t_robot_base          (T, 2, 4, 4)    world_T_base per arm (identity if uncalibrated)
    obs/images/camera_<i>_color       (T, H, W, 3)  uint8 RGB
    obs/images/camera_<i>_intrinsics  (T, 3, 3)
    obs/images/camera_<i>_extrinsics  (T, 4, 4)     cam_T_world (wrist cams: through FK each step)
    obs/images/camera_<i>_timestamp   (T,)          capture time of the frame used

Root attrs: rig + session metadata (task, instruction, operator, cameras, distortion, calibration
json, git / i2rt commits, conventions) and per-episode id, n_steps, start_time, duration_s.
Files are written to a temporary name and renamed, so a crash never leaves a half episode.
"""

import glob
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional

import h5py
import numpy as np


class EpisodeWriter:
    def __init__(self, output_dir: str, root_attrs: Dict[str, Any]) -> None:
        self.output_dir = output_dir
        self.video_root = os.path.join(output_dir, "videos")
        os.makedirs(self.video_root, exist_ok=True)
        self.root_attrs = root_attrs
        self.log_path = os.path.join(output_dir, "session_log.jsonl")
        self.episode_id = self._next_id()
        self.saved_ids: List[int] = []
        self._buf: Optional[Dict[str, List[np.ndarray]]] = None
        self.t_start = 0.0

    def _next_id(self) -> int:
        ids = [
            int(m.group(1))
            for p in glob.glob(os.path.join(self.output_dir, "episode_*.hdf5"))
            if (m := re.match(r"episode_(\d+)\.hdf5$", os.path.basename(p)))
        ]
        return max(ids) + 1 if ids else 0

    # ------------------------------------------------------------------ episode
    @property
    def recording(self) -> bool:
        return self._buf is not None

    @property
    def n_steps(self) -> int:
        return 0 if self._buf is None else len(self._buf.get("timestamp", ()))

    def video_dir(self, episode_id: Optional[int] = None) -> str:
        return os.path.join(self.video_root, str(self.episode_id if episode_id is None else episode_id))

    def start(self) -> None:
        self._buf = {}
        self.t_start = time.time()

    def add(self, step: Dict[str, np.ndarray]) -> None:
        assert self._buf is not None
        for k, v in step.items():
            self._buf.setdefault(k, []).append(np.asarray(v))

    def discard(self, reason: str) -> None:
        """Drop the episode being recorded (nothing reaches disk except its log line)."""
        if self._buf is None:
            return
        self._log({"event": "discarded", "episode_id": self.episode_id, "steps": self.n_steps,
                   "reason": reason})
        self._buf = None
        shutil.rmtree(self.video_dir(), ignore_errors=True)

    def save(self, episode_attrs: Optional[Dict[str, Any]] = None) -> Optional[str]:
        assert self._buf is not None
        buf, self._buf = self._buf, None
        T = len(buf.get("timestamp", []))
        if T == 0:
            return None
        path = os.path.join(self.output_dir, f"episode_{self.episode_id}.hdf5")
        tmp = path + ".tmp"
        with h5py.File(tmp, "w") as f:
            ts = np.asarray(buf["timestamp"])
            attrs = dict(self.root_attrs)
            attrs.update({
                "episode_id": self.episode_id,
                "n_steps": T,
                "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(ts[0]))),
                "duration_s": float(ts[-1] - ts[0]),
            })
            attrs.update(episode_attrs or {})
            for k, v in attrs.items():
                f.attrs[k] = v if not isinstance(v, (dict, list)) else json.dumps(v)
            for key, seq in buf.items():
                arr = np.stack(seq)
                kwargs: Dict[str, Any] = {}
                if key.endswith("_color"):
                    kwargs["chunks"] = (1,) + arr.shape[1:]
                f.create_dataset(key, data=arr, **kwargs)
        os.replace(tmp, path)
        self._log({"event": "saved", "episode_id": self.episode_id, "steps": T,
                   "seconds": float(buf["timestamp"][-1] - buf["timestamp"][0]),
                   "bytes": os.path.getsize(path)})
        self.saved_ids.append(self.episode_id)
        self.episode_id += 1
        return path

    def delete_last_saved(self) -> Optional[int]:
        """Delete the most recent episode saved in this session (file + videos)."""
        if not self.saved_ids:
            return None
        eid = self.saved_ids.pop()
        path = os.path.join(self.output_dir, f"episode_{eid}.hdf5")
        if os.path.exists(path):
            os.remove(path)
        shutil.rmtree(self.video_dir(eid), ignore_errors=True)
        self._log({"event": "deleted", "episode_id": eid})
        # Reuse the id only if it was the last one, so ids stay contiguous.
        if eid == self.episode_id - 1:
            self.episode_id = eid
        return eid

    # --------------------------------------------------------------------- log
    def _log(self, rec: Dict[str, Any]) -> None:
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def log_event(self, **rec: Any) -> None:
        self._log(dict(rec))

    def total_saved_minutes(self) -> float:
        """Recorded minutes of every episode still on disk (all sessions in this directory)."""
        total = 0.0
        for p in glob.glob(os.path.join(self.output_dir, "episode_*.hdf5")):
            try:
                with h5py.File(p, "r") as f:
                    ts = f["timestamp"]
                    if len(ts) > 1:
                        total += float(ts[-1] - ts[0])
            except OSError:
                pass
        return total / 60.0
