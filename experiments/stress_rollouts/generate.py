"""Predeclared four-run GUI-bounded stress suite, with explicit model holds."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from local_runtime.pusht_runtime import PushTRuntime
from local_runtime.recording import KEY_ORDER,TrajectoryRecorder
from experiments.long_horizon.generate import advance_same_absolute_action
from experiments.scripted_rollouts.generate import sha256,write_json


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    plans=[{"id":f"ep{episode}_s{seed}_{name}","episode":episode,"seed":seed,"key_phase":keys,
        "key_steps":100,"hold_steps":300,"steps":400,"commands":[keys]*100+["ADVANCE_SAME_ABSOLUTE_ACTION"]*300,
        "screen_intent":name,"intent_is_verified_contact":False}
        for episode,keys,name in ((0,"dj","bilateral_inward_then_hold"),(1,"wk","opposed_vertical_then_hold")) for seed in (42,43)]
    plan_doc={"predeclared_utc":"2026-09-22T06:37:35+00:00","source_type":"scripted_world_model_rollout","experiment":"exploratory_stress_suite",
        "total_steps":1600,"total_frames":1604,"adaptive_extension_permitted":False,"plans":plans,
        "dj_physical_direction_before_clamp":[0,-1,0,1],"wk_physical_direction_before_clamp":[1,0,-1,0],
        "bounds":"Original GUI normalized-action clamp [-1,1] in each coordinate.",
        "hold_semantics":"Original model dynamics advances on every hold transition with the100th action unchanged; not GUI idle."}
    plan_path=BASE/"plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text())==plan_doc
    else:
        write_json(plan_path,plan_doc)
    manifest_path=BASE/"dataset_manifest.json"
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        assert len(manifest["runs"])==4
        for run in manifest["runs"]:
            assert run["status"]=="complete" and sha256(ROOT/run["trajectory"])==run["trajectory_sha256"]
        print("SKIP_COMPLETE_DATASET",1604,flush=True)
        return
    sources=[Path(__file__),ROOT/"experiments/long_horizon/generate.py",ROOT/"local_runtime/pusht_runtime.py",ROOT/"local_runtime/recording.py",
        ROOT/"local_runtime/kinematics.py",ROOT/"interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt",
        ROOT/"interactive_world_sim/outputs/pusht_cam1/.hydra/config.yaml",ROOT/"interactive_world_sim/data/mini/pusht/val/episode_0.hdf5",
        ROOT/"interactive_world_sim/data/mini/pusht/val/episode_1.hdf5"]
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    assert hashes[str(sources[5].relative_to(ROOT))]=="a482b24564b039b1fb06da68e3bcf5f31b27508a0ea2e2bb200f7322008241e2"
    provenance={"source_type":"scripted_world_model_rollout","experiment":"exploratory_stress_suite","human_teleoperation":False,
        "files_sha256":hashes,"official_git_commit":"3ba69b41d070d7a56e79c287da5b24a7d90742aa","torch":torch.__version__,"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0),"timing":"Host wall-clock/monotonic inference timestamps; preview10fps is not physical time.",
        "no_physical_anomaly_labels":True,"predeclared_plan_sha256":sha256(plan_path)}
    runtime=None
    complete=[]
    for plan in plans:
        run_dir=BASE/"runs"/plan["id"]
        status_path=run_dir/"status.json"
        if status_path.exists():
            status=json.loads(status_path.read_text())
            assert status["status"]=="complete",f"Preserve incomplete run {run_dir}"
            assert sha256(ROOT/status["trajectory"])==status["trajectory_sha256"]
            complete.append(status)
            continue
        run_dir.mkdir(parents=True,exist_ok=False)
        write_json(run_dir/"plan.json",plan)
        write_json(run_dir/"input_provenance.json",provenance)
        status={"id":plan["id"],"episode":plan["episode"],"seed":plan["seed"],"key_phase":plan["key_phase"],"status":"running","started_utc":utc()}
        write_json(status_path,status)
        if runtime is None:
            runtime=PushTRuntime(ROOT,episode=plan["episode"],seed=plan["seed"])
        else:
            runtime.seed=plan["seed"]
            runtime.reset(plan["episode"])
        initial_action=runtime.action
        initial_normalized=runtime.normalized_action
        # Confirm mapping using the same official normalizer, before clipping.
        delta=np.array([1,0,-1,0] if plan["key_phase"]=="dj" else [0,1,0,-1],dtype=float)
        scaled=delta/(50.*runtime._action_range_scale)
        normalized_delta=np.array([-scaled[3],scaled[2],-scaled[1],scaled[0]])
        expected_normalized=np.clip(initial_normalized+normalized_delta,-1,1)
        expected_physical=runtime.normalizer["action"].unnormalize(torch.as_tensor(expected_normalized,device=runtime._device).reshape(1,4)).detach().cpu().numpy().reshape(4)
        mapping={"key_phase":plan["key_phase"],"normalized_delta_before_clamp":normalized_delta.tolist(),
            "first_expected_normalized_action":expected_normalized.tolist(),"first_expected_physical_action":expected_physical.tolist(),
            "first_expected_physical_delta":(expected_physical-initial_action).tolist(),
            "action_range_scale":runtime._action_range_scale.tolist()}
        normalizer_state=runtime.normalizer["action"].state_dict()
        mapping["physical_training_min"]=normalizer_state["params_dict.input_stats.min"].detach().cpu().numpy().tolist()
        mapping["physical_training_max"]=normalizer_state["params_dict.input_stats.max"].detach().cpu().numpy().tolist()
        recorder=TrajectoryRecorder(run_dir/"capture",runtime.frame,{**plan,**provenance,"initial_action":initial_action.tolist(),
            "initial_normalized_action":initial_normalized.tolist(),"mapping_precheck":mapping})
        recorder.file.attrs["source_type"]="scripted_world_model_rollout"
        recorder.file.attrs["experiment"]="exploratory_stress_suite"
        recorder.file.attrs["dynamics_advanced_every_transition"]=True
        latencies=[]
        start=time.perf_counter()
        print("START",plan["id"],flush=True)
        try:
            for index,command in enumerate(plan["commands"]):
                t0,m0=time.time(),time.perf_counter()
                keys=set() if command=="ADVANCE_SAME_ABSOLUTE_ACTION" else set(command)
                frame=advance_same_absolute_action(runtime) if not keys else runtime.step(keys)
                m1,t1=time.perf_counter(),time.time()
                if index==0:
                    assert np.allclose(runtime.normalized_action,expected_normalized,atol=1e-7)
                    assert np.allclose(runtime.action,expected_physical,atol=1e-7)
                    mapping["first_actual_physical_delta"]=(runtime.action-initial_action).tolist()
                    mapping["verified"]=True
                    write_json(run_dir/"mapping_validation.json",mapping)
                recorder.append(frame,runtime.action,runtime.normalized_action,keys,t0,t1,m0,m1)
                latencies.append(runtime.last_step_seconds)
                if (index+1)%100==0:
                    print("PROGRESS",plan["id"],index+1,flush=True)
            trajectory=recorder.close()
            with h5py.File(trajectory,"r") as data:
                actions=data["actions"][:]
                normalized=data["normalized_actions"][:]
                assert len(data["observations/images"])==401 and actions.shape==(400,4)
                assert np.isfinite(actions).all()
                assert np.array_equal(actions[100:],np.broadcast_to(actions[99],(300,4)))
                assert np.array_equal(normalized[100:],np.broadcast_to(normalized[99],(300,4)))
                assert not data["keys"][100:].any()
            actual_delta=np.diff(np.vstack([initial_action,actions]),axis=0)
            phases=[]
            for name,begin,end in (("keys",0,100),("same_action_advancement",100,400)):
                zero=np.all(actual_delta[begin:end]==0,axis=1)
                boundary=np.any(np.abs(normalized[begin:end])>=.999999,axis=1)
                phases.append({"phase":name,"steps":end-begin,"zero_action_delta_steps":int(zero.sum()),"zero_action_delta_fraction":float(zero.mean()),
                    "normalized_boundary_steps":int(boundary.sum()),"normalized_boundary_fraction":float(boundary.mean())})
            status.update(status="complete",finished_utc=utc(),steps=400,frames=401,trajectory=str(trajectory.relative_to(ROOT)),
                trajectory_sha256=sha256(trajectory),source_type="scripted_world_model_rollout",elapsed_seconds=time.perf_counter()-start,
                mean_inference_seconds=float(np.mean(latencies)),phase_statistics=phases,held_physical_target=actions[99].tolist(),
                held_normalized_target=normalized[99].tolist(),hold_exactly_constant_verified=True,control_mapping_verified=True)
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
    manifest={"created_utc":utc(),"source_type":"scripted_world_model_rollout","experiment":"exploratory_stress_suite","runs":complete,
        "total_steps":1600,"total_frames":1604,"predeclared_plan_sha256":sha256(plan_path),
        "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated()/1024**2}
    write_json(manifest_path,manifest)
    print("DATASET_COMPLETE",1604,flush=True)


if __name__=="__main__":
    main()
