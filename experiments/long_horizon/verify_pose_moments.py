"""Independent all-frame image-mask moments, without template pose optimization.

Centroid and principal-axis changes test whether apparent temporal pose change
is present in the segmented pixels themselves. They share color-segmentation
limitations and do not certify physical motion or object shape.
"""
from __future__ import annotations

import csv
from datetime import datetime,timezone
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
from shape_analysis.segmentation import segment_t


def moments(mask):
    yy,xx=np.nonzero(mask)
    points=np.column_stack([xx,yy]).astype(float)
    if len(points)<8:
        raise ValueError("Too few segmented pixels for moments")
    centroid=points.mean(axis=0)
    zero=points-centroid
    covariance=zero.T@zero/len(points)
    eigenvalues,eigenvectors=np.linalg.eigh(covariance)
    principal=eigenvectors[:,-1]
    angle=float(np.degrees(np.arctan2(principal[1],principal[0])))
    return {"centroid_x":float(centroid[0]),"centroid_y":float(centroid[1]),"pca_angle_mod180_deg":angle,
        "covariance_eigenvalue_small":float(eigenvalues[0]),"covariance_eigenvalue_large":float(eigenvalues[1]),
        "pca_eigenvalue_ratio":float(eigenvalues[1]/eigenvalues[0]),"area":len(points)}


def mod180_difference(a,b):
    return (a-b+90)%180-90


def controls():
    mask=np.zeros((128,128),np.uint8)
    cv2.rectangle(mask,(44,42),(83,51),1,-1)
    cv2.rectangle(mask,(59,52),(68,81),1,-1)
    initial=moments(mask)
    checks=[]
    for degrees in (-45,-22,0,17,40):
        # OpenCV positive angle is counterclockwise; image-clockwise uses minus.
        affine=cv2.getRotationMatrix2D((63.5,63.5),-degrees,1.)
        moved=cv2.warpAffine(mask,affine,(128,128),flags=cv2.INTER_NEAREST)
        found=moments(moved)
        angle=mod180_difference(found["pca_angle_mod180_deg"],initial["pca_angle_mod180_deg"])
        difference=abs(mod180_difference(angle,degrees))
        assert difference<2.5
        checks.append({"known_clockwise_rotation_deg":degrees,"pca_change_deg":angle,"absolute_error_deg":difference})
    shift=np.array([[1.,0.,7.],[0.,1.,-5.]])
    moved=moments(cv2.warpAffine(mask,shift,(128,128),flags=cv2.INTER_NEAREST))
    assert abs(moved["centroid_x"]-initial["centroid_x"]-7)<1e-10
    assert abs(moved["centroid_y"]-initial["centroid_y"]+5)<1e-10
    return {"independent_rectangle_union_controls":checks,"integer_translation_exact":True}


def main():
    validation=controls()
    dataset=json.loads((BASE/"dataset_manifest.json").read_text())
    fitted=json.loads((BASE/"sampled_shape_metrics.json").read_text())
    fitted={(r["run_id"],r["frame"]):r for r in fitted}
    template_doc=json.loads((ROOT/"analyses/first_baseline_20260922/template.json").read_text())
    t=template_doc["dimensions"]
    w,h,b,s=(t[k] for k in ("width","height","bar_height","stem_width"))
    area=w*b+s*(h-b)
    centroid_y_offset=(w*b*(-h/2+b/2)+s*(h-b)*b/2)/area
    all_rows,summaries=[],[]
    for run in dataset["runs"]:
        path=ROOT/run["trajectory"]
        assert sha256(path)==run["trajectory_sha256"]
        with h5py.File(path,"r") as data:
            images=data["observations/images"][:]
            actions=data["actions"][:]
            metadata=json.loads(data.attrs["metadata_json"])
        values=[moments(segment_t(image)["mask"]) for image in images]
        unwrapped=np.degrees(np.unwrap(np.radians([2*v["pca_angle_mod180_deg"] for v in values])))/2
        initial=values[0]
        rows=[]
        for index,value in enumerate(values):
            row={"run_id":run["id"],"protocol":run["protocol"],"seed":run["seed"],"frame":index,**value,
                "centroid_displacement_from_initial_px":float(np.hypot(value["centroid_x"]-initial["centroid_x"],value["centroid_y"]-initial["centroid_y"])),
                "pca_angle_change_unwrapped_deg":float(unwrapped[index]-unwrapped[0]),
                "fitted_centroid_agreement_px":None,"pca_vs_fitted_rotation_change_error_deg":None}
            if (run["id"],index) in fitted:
                fit=fitted[(run["id"],index)]
                angle=np.radians(fit["angle_deg"])
                predicted=np.array([fit["cx"]-centroid_y_offset*np.sin(angle),fit["cy"]+centroid_y_offset*np.cos(angle)])
                row["fitted_centroid_agreement_px"]=float(np.linalg.norm(predicted-[value["centroid_x"],value["centroid_y"]]))
                row["pca_vs_fitted_rotation_change_error_deg"]=abs(float(mod180_difference(row["pca_angle_change_unwrapped_deg"],fit["pose_angle_change_from_initial_deg"])))
            rows.append(row)
        milestones=[{k:rows[i][k] for k in ("frame","centroid_displacement_from_initial_px","pca_angle_change_unwrapped_deg","area","pca_eigenvalue_ratio")} for i in (0,30,50,60,100,120,150,180,200,240,250,300)]
        windows=[]
        for start,end in ((0,60),(60,120),(120,180),(180,240),(240,300)):
            windows.append({"first_frame":start,"last_frame":end,
                "centroid_endpoint_change_px":float(np.hypot(rows[end]["centroid_x"]-rows[start]["centroid_x"],rows[end]["centroid_y"]-rows[start]["centroid_y"])),
                "pca_endpoint_angle_change_deg":rows[end]["pca_angle_change_unwrapped_deg"]-rows[start]["pca_angle_change_unwrapped_deg"],
                "centroid_displacement_from_initial_at_end_px":rows[end]["centroid_displacement_from_initial_px"]})
        first_action=np.asarray(metadata["initial_action"],float)
        endpoints=[{"frame":i,"max_abs_target_difference_from_initial_m":float(np.max(np.abs(actions[i-1]-first_action)))} for i in (60,120,180,240,300)]
        center_errors=[r["fitted_centroid_agreement_px"] for r in rows if r["fitted_centroid_agreement_px"] is not None]
        angle_errors=[r["pca_vs_fitted_rotation_change_error_deg"] for r in rows if r["pca_vs_fitted_rotation_change_error_deg"] is not None]
        summary={"id":run["id"],"protocol":run["protocol"],"seed":run["seed"],"source":str(path),"source_sha256":run["trajectory_sha256"],
            "frames":len(rows),"final_centroid_displacement_px":rows[-1]["centroid_displacement_from_initial_px"],
            "final_pca_angle_change_deg":rows[-1]["pca_angle_change_unwrapped_deg"],
            "minimum_pca_eigenvalue_ratio":min(r["pca_eigenvalue_ratio"] for r in rows),
            "max_adjacent_pca_change_deg":float(np.max(np.abs(np.diff(unwrapped)))),
            "fitted_centroid_agreement_median_px":float(np.median(center_errors)),"fitted_centroid_agreement_max_px":float(np.max(center_errors)),
            "pca_vs_fitted_rotation_change_median_error_deg":float(np.median(angle_errors)),"pca_vs_fitted_rotation_change_max_error_deg":float(np.max(angle_errors)),
            "milestones":milestones,"sixty_step_windows":windows,"action_cycle_endpoints":endpoints}
        summaries.append(summary)
        all_rows.extend(rows)
        print(json.dumps({k:summary[k] for k in ("id","final_centroid_displacement_px","final_pca_angle_change_deg","minimum_pca_eigenvalue_ratio","fitted_centroid_agreement_max_px","pca_vs_fitted_rotation_change_max_error_deg")}),flush=True)
    with (BASE/"all_frame_pose_moments.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write_json(BASE/"all_frame_pose_moments.json",all_rows)
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"method":"Area centroid and principal axis of every segmented mask. No template fitting or pose optimization is used for these measurements.",
        "frames":len(all_rows),"runs":summaries,"validation":validation,
        "centroid_comparison":"Template cx/cy denotes bounding-box center, so fitted pose is converted to its analytic T area centroid before comparison.",
        "angle_comparison":"PCA axis is modulo180; doubled angles are unwrapped over time. Reported changes are relative to each run's first image.",
        "limitations":["Same fixed color segmentation as shape scores; threshold/visibility biases remain", "PCA changes can also reflect silhouette deformation or occlusion", "T moments are not physical pose GT", "Constant target is not a no-contact or stationary-object assumption", "Cycle endpoint pose changes are descriptive non-return, not a physical reversibility test"],
        "analysis_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),ROOT/"shape_analysis/segmentation.py")}}
    write_json(BASE/"pose_moments_validation.json",report)
    plots(all_rows)


def plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for col,protocol in enumerate(("constant_absolute_action","cyclic_left_arm")):
        for seed in (42,43):
            subset=[r for r in rows if r["protocol"]==protocol and r["seed"]==seed]
            x=[r["frame"] for r in subset]
            axes[0,col].plot(x,[r["centroid_displacement_from_initial_px"] for r in subset],label=f"seed{seed}")
            axes[1,col].plot(x,[r["pca_angle_change_unwrapped_deg"] for r in subset],label=f"seed{seed}")
        axes[0,col].set(title=protocol.replace("_"," "),ylabel="Mask area-centroid displacement (px)")
        axes[1,col].set(ylabel="Mask principal-axis angle change (deg)")
        for axis in axes[:,col]:
            axis.set(xlabel="Model transition index")
            axis.grid(alpha=.2)
            axis.legend()
            for step in (60,120,180,240,300):
                axis.axvline(step,color="gray",linewidth=.6,alpha=.3)
    fig.suptitle("Independent all-frame silhouette moments: no template pose optimization")
    fig.savefig(BASE/"pose_moments_chronology.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
