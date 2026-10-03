"""Generate a bounded, explicitly scripted world-model dataset on the local GPU.

This is not human teleoperation, physical-robot data, or synthetic mask imagery.
Completed runs are verified and skipped; existing incomplete runs are preserved.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from local_runtime.pusht_runtime import PushTRuntime
from local_runtime.recording import KEY_ORDER, TrajectoryRecorder


PLANS = [
    {"id": "ep0_s42_left_horizontal", "episode": 0, "seed": 42,
     "intent": "Left-arm horizontal approach, retreat, then approach; contact is not guaranteed.",
     "segments": [["d", 35], ["a", 35], ["d", 20]]},
    {"id": "ep0_s42_left_vertical", "episode": 0, "seed": 42,
     "intent": "Left-arm vertical pass, reverse, then horizontal approach; contact is not guaranteed.",
     "segments": [["w", 30], ["s", 30], ["d", 20]]},
    {"id": "ep0_s42_inward_retreat", "episode": 0, "seed": 42,
     "intent": "Both screen arms approach inward then retreat; intended squeeze, not verified contact.",
     "segments": [["dj", 35], ["al", 35]]},
    {"id": "ep0_s43_inward_retreat", "episode": 0, "seed": 43,
     "intent": "Exact same initial episode and controls as seed42 inward-retreat, with a different model random seed.",
     "segments": [["dj", 35], ["al", 35]]},
    {"id": "ep1_s42_inward_retreat", "episode": 1, "seed": 42,
     "intent": "Repeat both-arm inward-retreat controls from a second initial episode.",
     "segments": [["dj", 35], ["al", 35]]},
    {"id": "ep1_s43_left_rectangle", "episode": 1, "seed": 43,
     "intent": "Left-arm rectangular screen path; intended turning contacts are not guaranteed.",
     "segments": [["d", 20], ["w", 20], ["a", 20], ["s", 20]]},
    {"id": "ep1_s42_opposed_vertical", "episode": 1, "seed": 42,
     "intent": "Opposed vertical movements then inward approach; intended rotation, not verified rotation.",
     "segments": [["wk", 25], ["si", 25], ["dj", 25]]},
    {"id": "ep0_s42_opposed_sweep", "episode": 0, "seed": 42,
     "intent": "Four opposed two-arm sweep segments; intended varied contacts, not verified outcomes.",
     "segments": [["dk", 20], ["wj", 20], ["ai", 20], ["sl", 20]]},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def expanded_keys(plan: dict) -> list[str]:
    return [keys for keys, steps in plan["segments"] for _ in range(steps)]


def main() -> None:
    import torch
    plans = [{**plan, "action_key_sequence": expanded_keys(plan)} for plan in PLANS]
    plan_document = {"source_type": "scripted_world_model_rollout", "plans": plans,
                     "no_motion_holds": False, "total_steps": sum(len(p["action_key_sequence"]) for p in plans)}
    plan_path = BASE / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan_document:
            raise RuntimeError("Existing plan differs; preserve it and use a separate experiment directory.")
    else:
        write_json(plan_path, plan_document)
    checkpoint = ROOT / "interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt"
    configuration = ROOT / "interactive_world_sim/outputs/pusht_cam1/.hydra/config.yaml"
    downloaded = json.loads((ROOT / "research/references/DOWNLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    expected = next(item["entry"]["lfs"]["oid"] for item in downloaded["files"] if item["local_path"].endswith("best.ckpt"))
    actual = sha256(checkpoint)
    if actual != expected:
        raise RuntimeError("Checkpoint hash differs from the verified official download.")
    sources = {str(path.relative_to(ROOT)): sha256(path) for path in (
        checkpoint, configuration, ROOT / "local_runtime/pusht_runtime.py",
        ROOT / "local_runtime/kinematics.py", ROOT / "local_runtime/recording.py",
        ROOT / "local_runtime/assets/vx300s.urdf",
        ROOT / "interactive_world_sim/data/mini/pusht/val/episode_0.hdf5",
        ROOT / "interactive_world_sim/data/mini/pusht/val/episode_1.hdf5",
    )}
    provenance = {"files_sha256": sources, "official_git_commit": subprocess.check_output(
        ["git", "-C", str(ROOT / "interactive_world_sim"), "rev-parse", "HEAD"], text=True).strip(),
        "generator_sha256": sha256(Path(__file__)), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "control_semantics": "Original demo key mapping; each nonempty key set advances exactly one world-model step.",
        "timing_semantics": "Wall-clock host timestamps around GPU inference; not real-world robot timing. MP4 is constant10fps preview only.",
        "source_type": "scripted_world_model_rollout"}
    runtime = None
    manifest = []
    for plan in plans:
        run_dir = BASE / "runs" / plan["id"]
        status_path = run_dir / "status.json"
        if status_path.exists():
            previous = json.loads(status_path.read_text(encoding="utf-8"))
            if previous.get("status") != "complete":
                raise RuntimeError(f"Preserving incomplete run {run_dir}; inspect it before creating a new attempt.")
            artifact = ROOT / previous["trajectory"]
            if sha256(artifact) != previous["trajectory_sha256"]:
                raise RuntimeError(f"Completed run changed: {artifact}")
            manifest.append(previous)
            print("SKIP_COMPLETE", plan["id"], flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir / "plan.json", plan)
        write_json(run_dir / "input_provenance.json", provenance)
        status = {"id": plan["id"], "status": "running", "started_utc": utc(), "planned_steps": len(plan["action_key_sequence"])}
        write_json(status_path, status)
        if runtime is None:
            runtime = PushTRuntime(ROOT, episode=plan["episode"], seed=plan["seed"])
        else:
            runtime.seed = plan["seed"]
            runtime.reset(plan["episode"])
        metadata = {**plan, **provenance, "initial_action": runtime.action.tolist(),
                    "initial_normalized_action": runtime.normalized_action.tolist(),
                    "human_teleoperation": False, "intents_are_not_verified_outcomes": True,
                    "preview_fps": 10, "preview_timing": "Constant display rate, not observed wall-clock or physical time."}
        recorder = TrajectoryRecorder(run_dir / "capture", runtime.frame, metadata)
        recorder.file.attrs["source_type"] = "scripted_world_model_rollout"
        latencies = []
        start = time.perf_counter()
        print("START", plan["id"], plan["episode"], plan["seed"], len(plan["action_key_sequence"]), flush=True)
        try:
            for index, key_string in enumerate(plan["action_key_sequence"]):
                keys = set(key_string)
                started_unix, started_monotonic = time.time(), time.perf_counter()
                frame = runtime.step(keys)
                finished_monotonic, finished_unix = time.perf_counter(), time.time()
                recorder.append(frame, runtime.action, runtime.normalized_action, keys,
                                started_unix, finished_unix, started_monotonic, finished_monotonic)
                latencies.append(runtime.last_step_seconds)
                if (index + 1) % 20 == 0:
                    print("PROGRESS", plan["id"], index + 1, flush=True)
            trajectory = recorder.close()
            with h5py.File(trajectory, "r") as data:
                expected_keys = np.asarray([[int(key in key_string) for key in KEY_ORDER] for key_string in plan["action_key_sequence"]], dtype=np.uint8)
                if not np.array_equal(expected_keys, data["keys"]):
                    raise AssertionError("Recorded control sequence differs from immutable run plan")
                if len(data["observations/images"]) != len(expected_keys) + 1:
                    raise AssertionError("T+1 image / T action alignment failed")
                if not np.isfinite(data["actions"][...]).all():
                    raise AssertionError("Nonfinite recorded actions")
            status.update(status="complete", finished_utc=utc(), steps=len(latencies), frames=len(latencies) + 1,
                          elapsed_seconds=time.perf_counter() - start, mean_step_seconds=float(np.mean(latencies)),
                          trajectory=str(trajectory.relative_to(ROOT)), trajectory_sha256=sha256(trajectory),
                          source_type="scripted_world_model_rollout", episode=plan["episode"], seed=plan["seed"])
            write_json(status_path, status)
            manifest.append(status)
            print("COMPLETE", plan["id"], status["mean_step_seconds"], flush=True)
        except BaseException as error:
            if recorder.file is not None:
                recorder.file.attrs["complete"] = False
                recorder.file.attrs["failure"] = repr(error)
                recorder.file.flush()
                recorder.file.close()
                recorder.file = None
            status.update(status="failed", error=repr(error), finished_utc=utc(), preserved_steps=recorder.count)
            write_json(status_path, status)
            raise
    summary = {"source_type": "scripted_world_model_rollout", "created_utc": utc(), "runs": manifest,
               "total_steps": sum(run["steps"] for run in manifest), "total_frames": sum(run["frames"] for run in manifest),
               "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2}
    write_json(BASE / "dataset_manifest.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
