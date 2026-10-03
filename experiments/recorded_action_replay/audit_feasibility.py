"""Bounded read-only audit of recorded-command replay compatibility.

This does not run a model, convert future states into replay commands, or choose
an approximate time offset. FK is used only to demonstrate that recorded
commands and the dataset loader's observed-state conditioning differ.
"""
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from local_runtime.kinematics import pusht_action_from_joints


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(relative,start,end):
    path=ROOT/relative
    lines=path.read_text(encoding="utf-8").splitlines()
    return {"path":relative,"sha256":digest(path),"first_line":start,"last_line":end,
        "excerpt":"\n".join(f"{i+1}: {lines[i]}" for i in range(start-1,end))}


def main():
    utility=ROOT/"interactive_world_sim/interactive_world_sim/utils/action_utils.py"
    tree=ast.parse(utility.read_text(encoding="utf-8"))
    converter=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="joint_pos_to_action_primitive")
    modes=[]
    for node in ast.walk(converter):
        if isinstance(node,ast.Compare) and isinstance(node.left,ast.Name) and node.left.id=="ctrl_mode":
            modes.extend(v.value for v in node.comparators if isinstance(v,ast.Constant) and isinstance(v.value,str))
    assert "bimanual_push" in modes and "single_ee" not in modes
    data_path=ROOT/"interactive_world_sim/data/mini/pusht/val/episode_0.hdf5"
    with h5py.File(data_path,"r") as data:
        raw_action=data["action"][:]
        joint_action=data["joint_action"][:]
        joint_obs=data["obs/joint_pos"][:]
        bases=data["obs/world_t_robot_base"][:]
        stamps=data["timestamp"][:]
        shapes={k:list(data[k].shape) for k in ("action","joint_action","obs/joint_pos","obs/images/camera_1_color","timestamp")}
    # This is an audit of the candidate current bimanual_push conversion only.
    # It is NOT a claim that single_ee in the checkpoint is the same conversion.
    observed_state_xy=np.stack([pusht_action_from_joints(q,b) for q,b in zip(joint_obs,bases)])
    difference=raw_action-observed_state_xy
    discrepancy={"candidate_conversion":"current official bimanual_push semantics, using previously validated NumPy FK",
        "conversion_is_checkpoint_single_ee_verified":False,
        "first_recorded_action":raw_action[0].tolist(),"first_observed_state_candidate_condition":observed_state_xy[0].tolist(),
        "exact_same_index_equality":bool(np.array_equal(raw_action,observed_state_xy)),
        "max_abs_difference_m":float(np.max(np.abs(difference))),"mean_abs_difference_m":float(np.mean(np.abs(difference))),
        "per_dimension_max_abs_difference_m":np.max(np.abs(difference),axis=0).tolist(),
        "intended_use":"Demonstrate command/state non-equivalence only. No arrays fed to a model or saved as replay commands."}
    # Direct symbolic indexing trace of the official stage2 validation code.
    length=200
    raw_indices=np.arange(length)
    chunk=raw_indices[1:1+length]
    chunk=np.pad(chunk,(0,length-len(chunk)),mode="edge")
    history_length=1
    first_window=chunk[:history_length+1]
    alignment={"training_tensor_alignment":"sample image[t] and FK(obs/joint_pos[t]) retain the same index; skip_frame=1",
        "dynamics_interface":"action has T_hist + T_future entries. The first T_hist entries condition history tokens; a new token uses the next entry.",
        "stage2_validation_original_action_indices_first_window":first_window.tolist(),
        "stage2_validation_history_image_index":0,
        "stage2_validation_first_predicted_image_compared_to_gt_index":1,
        "stage2_validation_first_new_token_action_original_index":int(first_window[1]),
        "stage2_validation_action_offset_vs_same_index_training":1,
        "qualification":"Static apparent mismatch in the pinned source. Not a demonstrated error in the authors' historical training/evaluation runs.",
        "checkpoint_stage":3,"checkpoint_stage3_validation":"z_seq=z_gt, then decoder reconstruction; no dynamics rollout.",
        "checkpoint_action_mode":"single_ee","current_conversion_supports_checkpoint_action_mode":False,
        "saved_context_length":2,"context_length_usage":"Present in checkpoint dataset config but not read by current RealAlohaDataset or validation_step.",
        "official_demo_initial_context":"First image only; demo overrides model n_frames to10 and derives initial bimanual_push action from first observed joints."}
    snippets=[
        source("interactive_world_sim/interactive_world_sim/datasets/latent_dynamics/real_aloha_dataset.py",103,134),
        source("interactive_world_sim/interactive_world_sim/datasets/latent_dynamics/real_aloha_dataset.py",616,627),
        source("interactive_world_sim/interactive_world_sim/datasets/latent_dynamics/real_aloha_dataset.py",633,665),
        source("interactive_world_sim/interactive_world_sim/utils/action_utils.py",380,408),
        source("interactive_world_sim/interactive_world_sim/algorithms/latent_dynamics/latent_world_model.py",264,278),
        source("interactive_world_sim/interactive_world_sim/algorithms/latent_dynamics/latent_world_model.py",304,328),
        source("interactive_world_sim/interactive_world_sim/algorithms/latent_dynamics/latent_world_model.py",364,407),
        source("interactive_world_sim/interactive_world_sim/real_world/real_aloha_env.py",583,625),
        source("interactive_world_sim/outputs/pusht_cam1/.hydra/config.yaml",49,80),
        source("interactive_world_sim/outputs/pusht_cam1/.hydra/config.yaml",116,131),
    ]
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"stopped_before_replay_alignment_unverified",
        "model_inference_performed":False,"gpu_used":False,"generated_replay_frames":0,
        "requested_source_type_if_later_verified":"recorded_action_world_model_replay",
        "decision":"Do not generate a supposedly exact recorded-action replay until command/state mapping and time indexing are resolved.",
        "official_git_commit":"3ba69b41d070d7a56e79c287da5b24a7d90742aa","source_hdf5":str(data_path),"source_hdf5_sha256":digest(data_path),
        "dataset_shapes":shapes,"available_ctrl_modes":modes,"command_vs_candidate_state_condition":discrepancy,
        "timestamps":{"count":len(stamps),"duplicate_adjacent_count":int(np.sum(np.diff(stamps)==0)),
            "minimum_dt_seconds":float(np.min(np.diff(stamps))),"maximum_dt_seconds":float(np.max(np.diff(stamps))),
            "median_dt_seconds":float(np.median(np.diff(stamps))),
            "collection_semantics":"Nearest camera/robot observation to command timestamp within1/30s; otherwise preceding observation. HDF saves observation timestamps, not original action timestamps."},
        "alignment_audit":alignment,"source_evidence":snippets,
        "possible_next_protocol_after_resolution":"Explicitly distinguish recorded command replay from training-conditioning reconstruction. Start from a declared real context, retain actions associated with those history frames, and compare output frame index to a source index table. Do not substitute future observed joints for commands without labeling that different conditioning protocol.",
        "audit_sha256":digest(Path(__file__))}
    (BASE/"feasibility_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"command_discrepancy":discrepancy,"timestamp_audit":report["timestamps"],"alignment":alignment},indent=2))


if __name__=="__main__":
    main()
