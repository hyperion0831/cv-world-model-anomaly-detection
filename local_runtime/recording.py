"""Lossless observations and aligned actions for locally collected PushT episodes."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import cv2
import h5py
import numpy as np

KEY_ORDER = "wasdijkl"


class TrajectoryRecorder:
    def __init__(self, output_dir: Path, frame: np.ndarray, metadata: dict):
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.directory = Path(output_dir) / name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.path = self.directory / "trajectory.hdf5"
        self.file = h5py.File(self.path, "x")
        self.file.attrs["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
        self.file.attrs["alignment"] = "images[i] -- action[i] --> images[i+1]"
        self.file.attrs["key_order"] = KEY_ORDER
        self.file.attrs["image_color_space"] = "RGB"
        self.file.attrs["complete"] = False
        self.file.attrs["started_utc"] = datetime.now(timezone.utc).isoformat()
        self.file.create_dataset("observations/images", shape=(0, *frame.shape), maxshape=(None, *frame.shape), dtype="u1", chunks=(1, *frame.shape), compression="lzf")
        self.file.create_dataset("observations/timestamp_unix", shape=(0,), maxshape=(None,), dtype="f8")
        for name, size, dtype in [("actions", 4, "f4"), ("normalized_actions", 4, "f4"), ("keys", 8, "u1")]:
            self.file.create_dataset(name, shape=(0, size), maxshape=(None, size), dtype=dtype)
        for name in ["step_started_unix", "step_finished_unix", "step_started_monotonic", "step_finished_monotonic"]:
            self.file.create_dataset(name, shape=(0,), maxshape=(None,), dtype="f8")
        self._append("observations/images", frame)
        self._append("observations/timestamp_unix", time.time())
        self.file.flush()
        self.count = 0

    def _append(self, name, value):
        dataset = self.file[name]
        dataset.resize(dataset.shape[0] + 1, axis=0)
        dataset[-1] = value

    def append(self, frame, action, normalized_action, keys, started_unix, finished_unix, started_monotonic, finished_monotonic):
        if self.file is None:
            raise RuntimeError("Recording has already closed")
        frame = np.asarray(frame)
        if frame.shape != self.file["observations/images"].shape[1:] or frame.dtype != np.uint8:
            raise ValueError("Unexpected RGB frame")
        action, normalized_action = np.asarray(action), np.asarray(normalized_action)
        if action.shape != (4,) or normalized_action.shape != (4,) or not np.isfinite(action).all() or not np.isfinite(normalized_action).all():
            raise ValueError("Invalid action")
        self._append("observations/images", frame)
        self._append("observations/timestamp_unix", finished_unix)
        self._append("actions", action)
        self._append("normalized_actions", normalized_action)
        self._append("keys", [int(key in keys) for key in KEY_ORDER])
        for name, value in [("step_started_unix", started_unix), ("step_finished_unix", finished_unix), ("step_started_monotonic", started_monotonic), ("step_finished_monotonic", finished_monotonic)]:
            self._append(name, value)
        self.count += 1
        self.file.flush()

    def close(self):
        if self.file is None:
            return self.path
        self.file.attrs["complete"] = True
        self.file.attrs["ended_utc"] = datetime.now(timezone.utc).isoformat()
        self.file.attrs["transition_count"] = self.count
        self.file.close()
        self.file = None
        # Preview is indexed by model steps, not measured wall-clock time.
        # Use the HDF5 timestamps for timing analyses.
        if self.count:
            with h5py.File(self.path, "r") as data:
                frames = data["observations/images"]
                height, width = frames.shape[1:3]
                preview = self.directory / "preview_10fps.mp4"
                writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
                if writer.isOpened():
                    try:
                        for frame in frames:
                            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    finally:
                        writer.release()
        return self.path
