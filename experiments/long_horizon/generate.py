"""Four bounded long-horizon model protocols, separate from human recordings.

The constant-action protocol explicitly advances dynamics at every step. It is
not GUI idle: PushTRuntime.step(set()) intentionally performs no inference.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from local_runtime.pusht_runtime import PushTRuntime
from local_runtime.recording import KEY_ORDER, TrajectoryRecorder
from experiments.scripted_rollouts.generate import sha256, write_json


@torch.inference_mode()
def advance_same_absolute_action(runtime):
    """Upstream dynamics/history/render sequence with an unchanged action.

    This bounded experimental helper uses existing official model methods and
    modifies this session's state; it does not patch the production runtime.
    """
    start = time.perf_counter()
    runtime._action_history.append(runtime._current_action.clone())
    action = torch.cat(list(runtime._action_history), dim=0).float()[None]
    predicted = runtime.model.dynamics_forward(runtime._latent, action)
    runtime._latent = torch.cat([runtime._latent, predicted], dim=1)[:, -runtime.HISTORY_LENGTH:]
    runtime._frame = runtime._render()
    runtime._update_action_arrays()
    runtime.last_step_seconds = time.perf_counter() - start
    return runtime.frame


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    plans = []
    for seed in (42,43):
        for protocol in ("constant_absolute_action", "cyclic_left_arm"):
            commands = ["ADVANCE_SAME_ABSOLUTE_ACTION"]*300 if protocol == "constant_absolute_action" else [key for _ in range(5) for key in "dwas" for _ in range(15)]
            plans.append({"id":f"ep0_s{seed}_{protocol}", "episode":0, "seed":seed, "protocol":protocol,
                "steps":300, "commands":commands,
                "intent":"Observe accumulated image/latent change while model dynamics advances; not verified physical behavior.",
                "hold_semantics":"Every step invokes dynamics_forward with identical absolute target; not GUI idle.",
                "cyclic_semantics":"Five repeated screen-control cycles d15,w15,a15,s15. Contact is not guaranteed."})
    plan_document = {"source_type":"scripted_world_model_rollout", "total_steps":1200, "plans":plans}
    plan_path = BASE/"plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding="utf-8")) == plan_document, "Preserve changed existing plan"
    else:
        write_json(plan_path,plan_document)
    source_files = [ROOT/"interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt",
        ROOT/"interactive_world_sim/outputs/pusht_cam1/.hydra/config.yaml",ROOT/"local_runtime/pusht_runtime.py",
        ROOT/"local_runtime/recording.py",ROOT/"local_runtime/kinematics.py",ROOT/"interactive_world_sim/data/mini/pusht/val/episode_0.hdf5",Path(__file__)]
    hashes = {str(p.relative_to(ROOT)):sha256(p) for p in source_files}
    assert hashes[str(source_files[0].relative_to(ROOT))] == "a482b24564b039b1fb06da68e3bcf5f31b27508a0ea2e2bb200f7322008241e2"
    provenance = {"source_type":"scripted_world_model_rollout","human_teleoperation":False,"files_sha256":hashes,
        "official_git_commit":"3ba69b41d070d7a56e79c287da5b24a7d90742aa", "torch":torch.__version__,"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0), "model_steps_are_not_physical_time":True,
        "timestamps":"Host wall-clock/monotonic inference timestamps; preview10fps is an arbitrary display rate.",
        "no_anomaly_labels":True}
    runtime, complete = None, []
    for plan in plans:
        run_dir = BASE/"runs"/plan["id"]
        status_path = run_dir/"status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            assert status.get("status") == "complete", f"Preserving incomplete run: {run_dir}"
            assert sha256(ROOT/status["trajectory"]) == status["trajectory_sha256"]
            complete.append(status)
            print("SKIP_COMPLETE",plan["id"],flush=True)
            continue
        run_dir.mkdir(parents=True,exist_ok=False)
        write_json(run_dir/"plan.json",plan)
        write_json(run_dir/"input_provenance.json",provenance)
        status = {"id":plan["id"],"status":"running","started_utc":utc(),"episode":0,"seed":plan["seed"],"protocol":plan["protocol"]}
        write_json(status_path,status)
        if runtime is None:
            runtime=PushTRuntime(ROOT,episode=0,seed=plan["seed"])
        else:
            runtime.seed=plan["seed"]
            runtime.reset(0)
        initial_action = runtime.action
        initial_normalized = runtime.normalized_action
        initial_frame = runtime.frame
        initial_latent = runtime._latent[:,-1].clone()
        recorder=TrajectoryRecorder(run_dir/"capture",initial_frame,{**plan,**provenance,
            "initial_action":initial_action.tolist(),"initial_normalized_action":initial_normalized.tolist()})
        recorder.file.attrs["source_type"]="scripted_world_model_rollout"
        recorder.file.attrs["protocol"]=plan["protocol"]
        recorder.file.attrs["dynamics_advanced_every_transition"]=True
        latencies, diagnostics = [], []
        start=time.perf_counter()
        print("START",plan["id"],flush=True)
        try:
            for i,command in enumerate(plan["commands"]):
                t0,m0=time.time(),time.perf_counter()
                if command=="ADVANCE_SAME_ABSOLUTE_ACTION":
                    keys=set()
                    frame=advance_same_absolute_action(runtime)
                else:
                    keys=set(command)
                    frame=runtime.step(keys)
                m1,t1=time.perf_counter(),time.time()
                recorder.append(frame,runtime.action,runtime.normalized_action,keys,t0,t1,m0,m1)
                latencies.append(runtime.last_step_seconds)
                diagnostics.append({"frame":i+1,"latent_rms_from_initial":float(torch.mean((runtime._latent[:,-1]-initial_latent)**2).sqrt()),
                    "rgb_mae_from_initial_0_255":float(np.mean(np.abs(frame.astype(float)-initial_frame.astype(float))))})
                if (i+1)%50==0:
                    print("PROGRESS",plan["id"],i+1,flush=True)
            trajectory=recorder.close()
            with h5py.File(trajectory,"r") as data:
                actions=data["actions"][:]
                normalized=data["normalized_actions"][:]
                keys=data["keys"][:]
                assert data["observations/images"].shape==(301,128,128,3)
                assert actions.shape==(300,4) and np.isfinite(actions).all()
                expected=np.array([[int(k in cmd) if len(cmd)==1 else 0 for k in KEY_ORDER] for cmd in plan["commands"]],dtype=np.uint8)
                assert np.array_equal(keys,expected)
                assert np.all(data["step_finished_monotonic"][:]>=data["step_started_monotonic"][:])
                if plan["protocol"]=="constant_absolute_action":
                    assert np.array_equal(actions,np.broadcast_to(initial_action,actions.shape))
                    assert np.array_equal(normalized,np.broadcast_to(initial_normalized,normalized.shape))
            deltas=np.diff(np.vstack([initial_action,actions]),axis=0)
            no_change=np.all(deltas==0,axis=1)
            write_json(run_dir/"all_step_diagnostics.json",diagnostics)
            status.update(status="complete",finished_utc=utc(),trajectory=str(trajectory.relative_to(ROOT)),trajectory_sha256=sha256(trajectory),
                source_type="scripted_world_model_rollout",steps=300,frames=301,elapsed_seconds=time.perf_counter()-start,
                mean_inference_seconds=float(np.mean(latencies)),zero_absolute_action_delta_steps=int(no_change.sum()),
                zero_absolute_action_delta_fraction=float(no_change.mean()),
                normalized_boundary_steps=int(np.any(np.abs(normalized)>=.999999,axis=1).sum()),
                absolute_action_constant=bool(np.array_equal(actions,np.broadcast_to(initial_action,actions.shape))),
                final_rgb_mae_from_initial=diagnostics[-1]["rgb_mae_from_initial_0_255"],
                final_latent_rms_from_initial=diagnostics[-1]["latent_rms_from_initial"])
            write_json(status_path,status)
            complete.append(status)
            print("COMPLETE",json.dumps(status),flush=True)
        except BaseException as error:
            if recorder.file is not None:
                recorder.file.attrs["complete"]=False
                recorder.file.attrs["failure"]=repr(error)
                recorder.file.flush()
                recorder.file.close()
                recorder.file=None
            status.update(status="failed",error=repr(error),preserved_steps=recorder.count)
            write_json(status_path,status)
            raise
    manifest={"created_utc":utc(),"source_type":"scripted_world_model_rollout","runs":complete,
        "total_steps":sum(r["steps"] for r in complete),"total_frames":sum(r["frames"] for r in complete),
        "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated()/1024**2}
    write_json(BASE/"dataset_manifest.json",manifest)
    print("DATASET_COMPLETE",json.dumps(manifest),flush=True)


if __name__=="__main__":
    main()
