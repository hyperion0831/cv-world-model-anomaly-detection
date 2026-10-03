"""Independent integrity/protocol checks for the four long-horizon recordings."""
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.scripted_rollouts.generate import sha256,write_json
from local_runtime.recording import KEY_ORDER


def main():
    manifest=json.loads((BASE/"dataset_manifest.json").read_text())
    report=[]
    for run in manifest["runs"]:
        source=ROOT/run["trajectory"]
        assert sha256(source)==run["trajectory_sha256"]
        run_dir=source.parents[2]
        plan=json.loads((run_dir/"plan.json").read_text())
        provenance=json.loads((run_dir/"input_provenance.json").read_text())
        for name,digest in provenance["files_sha256"].items():
            assert sha256(ROOT/name)==digest
        with h5py.File(source,"r") as data:
            metadata=json.loads(data.attrs["metadata_json"])
            assert metadata["commands"]==plan["commands"]
            assert data.attrs["source_type"]=="scripted_world_model_rollout"
            assert bool(data.attrs["complete"]) and bool(data.attrs["dynamics_advanced_every_transition"])
            assert data["observations/images"].shape==(301,128,128,3)
            assert data["observations/images"].dtype==np.uint8
            actions=data["actions"][:]
            normalized=data["normalized_actions"][:]
            keys=data["keys"][:]
            expected=np.array([[int(k in c) if len(c)==1 else 0 for k in KEY_ORDER] for c in plan["commands"]],dtype=np.uint8)
            assert np.array_equal(keys,expected)
            assert actions.shape==normalized.shape==(300,4)
            assert np.isfinite(actions).all() and np.isfinite(normalized).all()
            for clock in ("unix","monotonic"):
                begin=data[f"step_started_{clock}"][:]
                end=data[f"step_finished_{clock}"][:]
                assert np.all(end>=begin) and np.all(np.diff(begin)>=0)
            assert np.array_equal(data["observations/timestamp_unix"][1:],data["step_finished_unix"][:])
            initial=np.asarray(metadata["initial_action"],dtype=np.float32)
            constant=bool(np.array_equal(actions,np.broadcast_to(initial,actions.shape)))
            if run["protocol"]=="constant_absolute_action":
                assert constant and not keys.any()
            else:
                assert not constant and np.all(keys.sum(axis=1)==1)
                assert not np.any(np.abs(normalized)>=.999999)
                assert not np.any(np.all(np.diff(np.vstack([initial,actions]),axis=0)==0,axis=1))
        capture=cv2.VideoCapture(str(source.parent/"preview_10fps.mp4"))
        decoded=0
        while True:
            ok,frame=capture.read()
            if not ok:
                break
            assert frame.shape==(128,128,3)
            decoded+=1
        fps=capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        assert decoded==301 and fps==10
        diagnostics=json.loads((run_dir/"all_step_diagnostics.json").read_text())
        assert len(diagnostics)==300 and all(d["frame"]==i+1 for i,d in enumerate(diagnostics))
        assert all(np.isfinite([d["latent_rms_from_initial"],d["rgb_mae_from_initial_0_255"]]).all() for d in diagnostics)
        report.append({"id":run["id"],"frames":301,"transitions":300,"preview_decoded_frames":decoded,"absolute_action_constant":constant,
            "all_timestamps_and_keys_aligned":True,"all_input_sha256_match":True,"source_sha256":run["trajectory_sha256"]})
    metrics=json.loads((BASE/"sampled_shape_metrics.json").read_text())
    assert len(metrics)==124
    assert all(r["segmentation_valid"] and np.isfinite([r["shape_error"],r["tolerant_shape_error"],r["cx"],r["cy"],r["angle_deg"]]).all() for r in metrics)
    queue=json.loads((BASE/"review_candidates.json").read_text())
    assert len(queue)==len({(r["source"],r["frame"]) for r in queue})==32
    value={"status":"passed","raw_frames":1204,"transitions":1200,"sampled_metrics":124,"review_candidates":32,
        "runs":report,"validator_sha256":sha256(Path(__file__))}
    write_json(BASE/"artifact_validation.json",value)
    print(json.dumps(value,indent=2))


if __name__=="__main__":
    main()
