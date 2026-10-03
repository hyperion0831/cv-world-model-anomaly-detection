"""CPU-only recorder check: lossless source, transition alignment, preview decode."""
import json
from pathlib import Path
import time

import cv2
import h5py
import numpy as np

from local_runtime.recording import KEY_ORDER, TrajectoryRecorder


def main():
    out = Path(__file__).resolve().parent / "recorder_artifacts"
    rng = np.random.default_rng(2307)
    frames = [rng.integers(0, 256, (128, 128, 3), dtype=np.uint8) for _ in range(5)]
    # Large colored regions detect an accidental RGB/BGR reversal in preview.
    for frame in frames:
        frame[:64, :64] = [255, 0, 0]
        frame[:64, 64:] = [0, 255, 0]
        frame[64:, :64] = [0, 0, 255]
    initial = frames[0].copy()
    recorder = TrajectoryRecorder(out, initial, {"validation": "lossless RGB and aligned transitions"})
    initial[:] = 0  # Saved observations must not alias a mutable source buffer.
    keysets = [{"w", "l"}, {"s", "i"}, {"a", "d", "j", "k"}, set(KEY_ORDER)]
    actions, normalized, clocks = [], [], []
    for i, frame in enumerate(frames[1:]):
        action = np.array([i + .01, i + .02, i + .03, i + .04], dtype=np.float32)
        norm = np.array([-.5, -.25, .25, .5], dtype=np.float32) * (i + 1) / 4
        actions.append(action.copy())
        normalized.append(norm.copy())
        started = time.time()
        monotonic = time.perf_counter()
        stamps = (started, started + .003, monotonic, monotonic + .003)
        clocks.append(stamps)
        source = frame.copy()
        recorder.append(source, action, norm, keysets[i], *stamps)
        source[:] = 0
        action[:] = 0
        norm[:] = 0
    path = recorder.close()
    assert recorder.close() == path, "close must be idempotent"
    with h5py.File(path, "r") as data:
        assert bool(data.attrs["complete"])
        assert data.attrs["transition_count"] == 4
        assert data.attrs["image_color_space"] == "RGB"
        assert data.attrs["alignment"] == "images[i] -- action[i] --> images[i+1]"
        assert data.attrs["key_order"] == KEY_ORDER
        assert json.loads(data.attrs["metadata_json"])["validation"]
        np.testing.assert_array_equal(data["observations/images"], np.stack(frames))
        np.testing.assert_array_equal(data["actions"], np.stack(actions))
        np.testing.assert_array_equal(data["normalized_actions"], np.stack(normalized))
        expected_keys = [[int(key in keys) for key in KEY_ORDER] for keys in keysets]
        np.testing.assert_array_equal(data["keys"], expected_keys)
        for i, name in enumerate(("step_started_unix", "step_finished_unix", "step_started_monotonic", "step_finished_monotonic")):
            np.testing.assert_array_equal(data[name], np.asarray(clocks)[:, i])
        np.testing.assert_array_equal(data["observations/timestamp_unix"][1:], np.asarray(clocks)[:, 1])
        assert len(data["observations/timestamp_unix"]) == 5
    capture = cv2.VideoCapture(str(path.parent / "preview_10fps.mp4"))
    assert capture.isOpened(), "preview must decode"
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 128
    assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 128
    assert capture.get(cv2.CAP_PROP_FPS) == 10
    decoded = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    assert len(decoded) == 5, "preview must include initial observation"
    for frame in decoded:
        assert np.argmax(frame[16:48, 16:48].mean((0, 1))) == 0
        assert np.argmax(frame[16:48, 80:112].mean((0, 1))) == 1
        assert np.argmax(frame[80:112, 16:48].mean((0, 1))) == 2
    try:
        recorder.append(frames[0], actions[0], normalized[0], set(), *clocks[0])
    except RuntimeError:
        pass
    else:
        raise AssertionError("append after close must reject")
    empty = TrajectoryRecorder(out, frames[0], {"validation": "empty episode"})
    empty_path = empty.close()
    assert empty.close() == empty_path
    with h5py.File(empty_path, "r") as data:
        assert bool(data.attrs["complete"])
        assert data.attrs["transition_count"] == 0
        assert data["observations/images"].shape[0] == 1
        assert data["actions"].shape[0] == 0
    print(json.dumps({"passed": True, "trajectory": str(path), "empty_trajectory": str(empty_path), "transitions": 4, "observations": 5, "decoded_preview_frames": len(decoded), "preview_fps": 10}, indent=2))


if __name__ == "__main__":
    main()
