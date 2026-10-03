"""Describe long-horizon runs with fixed-template scores and human-review frames."""
from __future__ import annotations

import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.scripted_rollouts.generate import sha256,write_json
from shape_analysis.geometry import TTemplate,fit_pose
from shape_analysis.metrics_v2 import measure_shape
from shape_analysis.segmentation import segment_t,contact_flags,config_dict


def csv_save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:";".join(v) if isinstance(v,list) else v for k,v in row.items()} for row in rows)


def stats(values):
    x=np.asarray([v for v in values if v is not None],dtype=float)
    return {"count":len(x),"min":float(x.min()),"median":float(np.median(x)),"mean":float(x.mean()),"max":float(x.max())}


def sheet(images,frames,title,path,lookup):
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",14)
    result=Image.new("RGB",(8*192,244),"white")
    draw=ImageDraw.Draw(result)
    draw.text((6,5),title+" | scripted world-model outputs; no anomaly labels",font=font,fill="black")
    for i,index in enumerate(frames):
        result.paste(Image.fromarray(images[index]).resize((192,192),Image.Resampling.NEAREST),(i*192,26))
        row=lookup.get(index)
        text=f"f{index} err={row['shape_error']:.3f}" if row and row["shape_error"] is not None else f"f{index} invalid"
        draw.text((i*192+4,220),text,font=font,fill="black")
    result.save(path)


def main():
    dataset=json.loads((BASE/"dataset_manifest.json").read_text())
    template_path=ROOT/"analyses/first_baseline_20260922/template.json"
    template_doc=json.loads(template_path.read_text())
    template=TTemplate(**template_doc["dimensions"])
    assert sha256(Path(template_doc["reference_recording"]))==template_doc["reference_sha256"]
    with h5py.File(template_doc["reference_recording"],"r") as ref:
        area_reference=segment_t(ref["observations/images"][template_doc["reference_frame"]])["area"]
    summaries,all_rows,candidates,all_diagnostics=[],[],[],[]
    for run in dataset["runs"]:
        source=ROOT/run["trajectory"]
        assert sha256(source)==run["trajectory_sha256"]
        run_dir=source.parents[2]
        out=run_dir/"analysis"
        out.mkdir(exist_ok=True)
        with h5py.File(source,"r") as data:
            images=data["observations/images"][:]
            actions=data["actions"][:]
            normalized=data["normalized_actions"][:]
            metadata=json.loads(data.attrs["metadata_json"])
            assert bool(data.attrs["complete"]) and bool(data.attrs["dynamics_advanced_every_transition"])
            assert len(images)==len(actions)+1==301
            assert np.isfinite(actions).all()
        seg=[segment_t(image) for image in images]
        colors=[{"frame":i,"area":s["area"],"valid":bool(s["valid"]),"component_fraction":s["component_fraction"],"flags":s["flags"]} for i,s in enumerate(seg)]
        csv_save(out/"all_frame_color_stats.csv",colors)
        rows=[]
        initial_pose=None
        for index in range(0,301,10):
            s=seg[index]
            pose=fit_pose(s["mask"],template,initial_pose=initial_pose) if s["valid"] else None
            if index==0:
                initial_pose=pose
            fitted=pose["mask"] if pose else np.zeros((128,128),bool)
            contact=contact_flags(images[index],fitted)
            metrics=measure_shape(s["mask"],fitted,tolerance_px=1.,normalization_length_px=max(template.width,template.height),
                reference_area_px=area_reference,possible_occlusion=contact["possible_occlusion"],segmentation_flags=s["flags"])
            row={"run_id":run["id"],"protocol":run["protocol"],"seed":run["seed"],"frame":index,
                "segmentation_valid":bool(s["valid"]),"orange_overlap_pixels":contact["orange_overlap_pixels"],
                "gripper_nearby":contact["gripper_nearby"],"cx":pose["cx"] if pose else None,"cy":pose["cy"] if pose else None,
                "angle_deg":pose["angle_deg"] if pose else None,
                "pose_center_displacement_from_initial_px":float(np.hypot(pose["cx"]-initial_pose["cx"],pose["cy"]-initial_pose["cy"])) if pose and initial_pose else None,
                "pose_angle_change_from_initial_deg":float((pose["angle_deg"]-initial_pose["angle_deg"]+180)%360-180) if pose and initial_pose else None,
                **metrics}
            rows.append(row)
        csv_save(out/"sampled_shape_metrics.csv",rows)
        write_json(out/"sampled_shape_metrics.json",rows)
        lookup={r["frame"]:r for r in rows}
        selected={i:"time_stratified" for i in range(0,301,50)}
        for row in sorted(rows,key=lambda r:-(r["shape_error"] if r["shape_error"] is not None else 2)):
            if row["frame"] not in selected:
                selected[row["frame"]]="high_residual" if row["shape_error"] is not None else "quality_flag"
                break
        sheet(images,sorted(selected),run["id"],out/"review_contact_sheet.png",lookup)
        for index,reason in sorted(selected.items()):
            candidates.append({"source":str(source.resolve()),"frame":index,"reason":reason,"source_type":"scripted_world_model_rollout",
                "scenario":run["id"],"source_sha256":run["trajectory_sha256"],
                "selection_method":"Every50steps including0/300 plus highest sampled residual not already selected; maximum8."})
        initial_action=np.asarray(metadata["initial_action"],dtype=np.float32)
        constant=bool(np.array_equal(actions,np.broadcast_to(initial_action,actions.shape)))
        if run["protocol"]=="constant_absolute_action":
            assert constant
        delta=np.diff(np.vstack([initial_action,actions]),axis=0)
        diagnostics=json.loads((run_dir/"all_step_diagnostics.json").read_text())
        all_diagnostics.append((run,diagnostics))
        summary={**run,"sampled_frames":len(rows),"valid_segmentation_all_frames":sum(s["valid"] for s in seg),
            "area_all_frames":stats([s["area"] for s in seg]),"sampled_possible_occlusion_frames":[r["frame"] for r in rows if r["visibility_status"]=="possible_occlusion"],
            "shape_error":stats([r["shape_error"] for r in rows]),"tolerant_shape_error":stats([r["tolerant_shape_error"] for r in rows]),
            "max_sampled_center_displacement_px":max(r["pose_center_displacement_from_initial_px"] for r in rows),
            "final_sampled_center_displacement_px":rows[-1]["pose_center_displacement_from_initial_px"],
            "final_sampled_angle_change_deg":rows[-1]["pose_angle_change_from_initial_deg"],
            "final_shape_error":rows[-1]["shape_error"],"final_tolerant_shape_error":rows[-1]["tolerant_shape_error"],
            "absolute_action_constant_verified":constant,"zero_action_delta_steps_verified":int(np.all(delta==0,axis=1).sum()),
            "normalized_boundary_steps_verified":int(np.any(np.abs(normalized)>=.999999,axis=1).sum()),
            "contact_sheet":str((out/"review_contact_sheet.png").relative_to(ROOT)),
            "interpretation":"Image appearance, segmentation and fitted pose changes; not ground-truth physical deformation or anomaly labels."}
        write_json(out/"summary.json",summary)
        summaries.append(summary)
        all_rows.extend(rows)
        print("EVALUATED",run["id"],json.dumps({k:summary[k] for k in ("shape_error","tolerant_shape_error","max_sampled_center_displacement_px","final_sampled_center_displacement_px","final_sampled_angle_change_deg")}),flush=True)
    write_json(BASE/"sampled_shape_metrics.json",all_rows)
    csv_save(BASE/"sampled_shape_metrics.csv",all_rows)
    write_json(BASE/"review_candidates.json",candidates)
    plot(all_rows,all_diagnostics)
    summary={"created_utc":datetime.now(timezone.utc).isoformat(),"source_type":"scripted_world_model_rollout","runs":summaries,
        "total_frames":dataset["total_frames"],"total_steps":dataset["total_steps"],"sampled_metric_rows":len(all_rows),"sampling_stride":10,
        "shared_template":template_doc,"segmentation_config":config_dict(),"reference_area_px":area_reference,"fixed_tolerance_px":1,
        "constant_action_protocol":"Dynamics explicitly advances every transition with the same absolute action; this is not GUI idle.",
        "metric_limit":"No physical shape/pose GT. Fitted center/angle are image-template measurements. Whole-image MAE and latent RMS include grippers/background.",
        "analysis_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),ROOT/"shape_analysis/geometry.py",ROOT/"shape_analysis/metrics_v2.py",ROOT/"shape_analysis/segmentation.py",template_path)},
        "review_candidates":len(candidates)}
    write_json(BASE/"analysis_summary.json",summary)
    print("COMPLETE",len(all_rows),"metrics",len(candidates),"candidates",flush=True)


def plot(rows,diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for run,detail in diagnostics:
        selected=[r for r in rows if r["run_id"]==run["id"]]
        label=f"{run['protocol']} seed{run['seed']}"
        x=[r["frame"] for r in selected]
        axes[0,0].plot(x,[r["shape_error"] for r in selected],label=label)
        axes[0,1].plot(x,[r["tolerant_shape_error"] for r in selected],label=label)
        axes[1,0].plot(x,[r["pose_center_displacement_from_initial_px"] for r in selected],label=label)
        axes[1,1].plot([r["frame"] for r in detail],[r["latent_rms_from_initial"] for r in detail],label=label)
    for axis,title in zip(axes.flat,("Fixed-template 1-IoU","One-pixel-tolerant discrepancy","Fitted center displacement from initial (px)","Latent RMS from initial (whole scene)")):
        axis.set(title=title,xlabel="Model transition index")
        axis.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("300-step scripted model advancement: descriptive changes, no physical-anomaly labels")
    fig.savefig(BASE/"long_horizon_measurements.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
