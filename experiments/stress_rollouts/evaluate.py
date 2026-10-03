"""Describe the predeclared stress suite without automatic physical labels."""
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
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:";".join(v) if isinstance(v,list) else v for k,v in r.items()} for r in rows)


def statistics(values):
    x=np.asarray([v for v in values if v is not None],float)
    return {"count":len(x),"min":float(x.min()),"median":float(np.median(x)),"mean":float(x.mean()),"max":float(x.max())} if len(x) else {"count":0}


def sheet(images,indices,title,destination,lookup):
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",14)
    canvas=Image.new("RGB",(8*192,263),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((6,4),title+" | keys1-100; constant-target model advancement101-400",font=font,fill="black")
    draw.text((6,22),"Exploratory scripted model outputs; residuals are not physical-deformation labels.",font=font,fill="black")
    for i,index in enumerate(indices):
        canvas.paste(Image.fromarray(images[index]).resize((192,192),Image.Resampling.NEAREST),(i*192,43))
        row=lookup.get(index)
        label=f"f{index} err={row['shape_error']:.3f}" if row and row["shape_error"] is not None else f"f{index}: score unavailable"
        draw.text((i*192+3,239),label,font=font,fill="black")
    canvas.save(destination)


def main():
    manifest=json.loads((BASE/"dataset_manifest.json").read_text())
    template_path=ROOT/"analyses/first_baseline_20260922/template.json"
    ref=json.loads(template_path.read_text())
    template=TTemplate(**ref["dimensions"])
    assert sha256(Path(ref["reference_recording"]))==ref["reference_sha256"]
    with h5py.File(ref["reference_recording"],"r") as source:
        reference_area=segment_t(source["observations/images"][ref["reference_frame"]])["area"]
    all_rows,summaries,candidates,validation=[],[],[],[]
    for run in manifest["runs"]:
        path=ROOT/run["trajectory"]
        assert sha256(path)==run["trajectory_sha256"]
        run_dir=path.parents[2]
        out=run_dir/"analysis"
        out.mkdir(exist_ok=True)
        with h5py.File(path,"r") as data:
            images=data["observations/images"][:]
            actions=data["actions"][:]
            normal=data["normalized_actions"][:]
            metadata=json.loads(data.attrs["metadata_json"])
            assert bool(data.attrs["complete"]) and bool(data.attrs["dynamics_advanced_every_transition"])
            assert images.shape==(401,128,128,3) and actions.shape==normal.shape==(400,4)
            assert np.isfinite(actions).all() and np.isfinite(normal).all()
            assert np.array_equal(actions[100:],np.broadcast_to(actions[99],(300,4)))
            assert np.array_equal(normal[100:],np.broadcast_to(normal[99],(300,4)))
            expected_keys=np.array([[int(k in command) if len(command)==2 else 0 for k in data.attrs["key_order"]] for command in metadata["commands"]],np.uint8)
            assert np.array_equal(data["keys"][:],expected_keys)
            for clock in ("unix","monotonic"):
                starts=data[f"step_started_{clock}"][:]
                ends=data[f"step_finished_{clock}"][:]
                assert np.all(ends>=starts) and np.all(np.diff(starts)>=0)
            assert np.array_equal(data["observations/timestamp_unix"][1:],data["step_finished_unix"][:])
        seg=[segment_t(image) for image in images]
        colors=[]
        for index,item in enumerate(seg):
            mask=item["mask"]
            border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            colors.append({"frame":index,"phase":"initial" if index==0 else "key_input" if index<=100 else "constant_action_advancement",
                "area":item["area"],"valid":bool(item["valid"]),"component_fraction":item["component_fraction"],
                "mask_touches_image_border":border,"flags":item["flags"]})
        csv_save(out/"all_frame_color_stats.csv",colors)
        rows=[]
        for index in range(0,401,20):
            item=seg[index]
            fitted=fit_pose(item["mask"],template) if item["valid"] else None
            predicted=fitted["mask"] if fitted else np.zeros((128,128),bool)
            contact=contact_flags(images[index],predicted)
            flags=item["flags"]+(["mask_touches_image_border"] if colors[index]["mask_touches_image_border"] else [])
            measured=measure_shape(item["mask"],predicted,tolerance_px=1.,normalization_length_px=max(template.width,template.height),
                reference_area_px=reference_area,possible_occlusion=contact["possible_occlusion"],segmentation_flags=flags)
            rows.append({"run_id":run["id"],"episode":run["episode"],"seed":run["seed"],"frame":index,"phase":colors[index]["phase"],
                "segmentation_valid":bool(item["valid"]),"component_fraction":item["component_fraction"],
                "mask_touches_image_border":colors[index]["mask_touches_image_border"],"orange_overlap_pixels":contact["orange_overlap_pixels"],
                "gripper_nearby":contact["gripper_nearby"],"cx":fitted["cx"] if fitted else None,"cy":fitted["cy"] if fitted else None,
                "angle_deg":fitted["angle_deg"] if fitted else None,**measured})
        write_json(out/"sampled_shape_metrics.json",rows)
        csv_save(out/"sampled_shape_metrics.csv",rows)
        lookup={r["frame"]:r for r in rows}
        sheet(images,[0,80,100,120,160,200,300,400],run["id"],out/"pre_post_contact_sheet.png",lookup)
        selected={i:"time_stratified" for i in (0,100,200,300,400)}
        for row in sorted(rows,key=lambda r:-(r["shape_error"] if r["shape_error"] is not None else -1)):
            if len(selected)>=7:
                break
            if row["frame"] not in selected and row["shape_error"] is not None:
                selected[row["frame"]]="high_residual"
        qualities=[r["frame"] for r in rows if r["visibility_status"]=="possible_occlusion"]+[r["frame"] for r in colors if not r["valid"] or r["flags"] or r["mask_touches_image_border"]]
        for index in qualities:
            if len(selected)>=8:
                break
            if index not in selected:
                selected[index]="quality_flag"
        for index,reason in sorted(selected.items()):
            candidates.append({"source":str(path.resolve()),"frame":index,"reason":reason,"source_type":"scripted_world_model_rollout",
                "scenario":run["id"],"source_sha256":run["trajectory_sha256"],
                "selection_method":"Fixed phase/time frames; two highest sampled residuals not already selected; one quality flag if available; no labels."})
        possible=[r["frame"] for r in rows if r["visibility_status"]=="possible_occlusion"]
        summary={**run,"sampled_frames":len(rows),"valid_segmentation_frames":sum(r["valid"] for r in colors),
            "invalid_segmentation_frames":[r["frame"] for r in colors if not r["valid"]],
            "border_touch_frames":[r["frame"] for r in colors if r["mask_touches_image_border"]],
            "quality_flag_frames":[r["frame"] for r in colors if r["flags"]],"sampled_possible_occlusion_frames":possible,
            "all_frame_area":statistics([r["area"] for r in colors]),"shape_error":statistics([r["shape_error"] for r in rows]),
            "tolerant_shape_error":statistics([r["tolerant_shape_error"] for r in rows]),
            "pre_post_contact_sheet":str((out/"pre_post_contact_sheet.png").relative_to(ROOT)),
            "final_shape_error":rows[-1]["shape_error"],"final_tolerant_shape_error":rows[-1]["tolerant_shape_error"],
            "interpretation":"Image-mask discrepancy only. Missing/fragmented masks, border visibility and possible occlusion remain separate quality states."}
        write_json(out/"summary.json",summary)
        summaries.append(summary)
        all_rows.extend(rows)
        cap=cv2.VideoCapture(str(path.parent/"preview_10fps.mp4"))
        count=0
        while True:
            okay,frame=cap.read()
            if not okay:
                break
            assert frame.shape==(128,128,3)
            count+=1
        assert cap.get(cv2.CAP_PROP_FPS)==10 and count==401
        cap.release()
        provenance=json.loads((run_dir/"input_provenance.json").read_text())
        assert all(sha256(ROOT/name)==digest for name,digest in provenance["files_sha256"].items())
        assert json.loads((run_dir/"mapping_validation.json").read_text())["verified"]
        validation.append({"id":run["id"],"frames":401,"actions":400,"decoded_preview_frames":count,
            "hashes_keys_timestamps_alignment_pass":True,"hold_action_constancy_pass":True,"control_mapping_pass":True})
        print("EVALUATED",run["id"],json.dumps({k:summary[k] for k in ("valid_segmentation_frames","shape_error","tolerant_shape_error","sampled_possible_occlusion_frames")}),flush=True)
    write_json(BASE/"sampled_shape_metrics.json",all_rows)
    csv_save(BASE/"sampled_shape_metrics.csv",all_rows)
    write_json(BASE/"review_candidates.json",candidates)
    plots(all_rows)
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"source_type":"scripted_world_model_rollout","experiment":"exploratory_stress_suite",
        "total_steps":1600,"total_frames":1604,"sampled_metric_rows":len(all_rows),"sampling_stride":20,"runs":summaries,
        "predeclared_plan_sha256":manifest["predeclared_plan_sha256"],"shared_template":ref,"segmentation_config":config_dict(),
        "fixed_tolerance_px":1,"adaptive_runs_added":False,"review_candidates":len(candidates),"normal_or_anomaly_labels_assigned":False,
        "scope":"Four specified sustained controls within original GUI clamp bounds; physical contact not verified.",
        "analysis_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),ROOT/"shape_analysis/geometry.py",ROOT/"shape_analysis/metrics_v2.py",ROOT/"shape_analysis/segmentation.py")}}
    write_json(BASE/"analysis_summary.json",report)
    write_json(BASE/"artifact_validation.json",{"status":"passed","raw_frames":1604,"actions":1600,"sampled_rows":len(all_rows),"runs":validation})
    print("ANALYSIS_COMPLETE",len(all_rows),flush=True)


def plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    for name in dict.fromkeys(r["run_id"] for r in rows):
        subset=[r for r in rows if r["run_id"]==name]
        for axis,key in zip(axes,("shape_error","tolerant_shape_error")):
            axis.plot([r["frame"] for r in subset],[r[key] if r[key] is not None else np.nan for r in subset],marker=".",label=name)
    for axis,title in zip(axes,("Fixed-template1-IoU","One-pixel-tolerant discrepancy")):
        axis.set(title=title,xlabel="Model transition index")
        axis.axvline(100,color="black",linestyle="--",linewidth=1,label="Begin constant-target advancement")
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Predeclared exploratory stress suite: image residuals, no physical-deformation labels")
    fig.savefig(BASE/"stress_measurements.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
