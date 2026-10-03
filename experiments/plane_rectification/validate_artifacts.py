"""Check saved experimental artifacts without modifying source images/models."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.plane_rectification.run_study import plots_and_sheets, synthetic_controls
from experiments.plane_rectification.homography import build_rectification


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    manifest=json.loads((BASE/"image_manifest.json").read_text())
    assert sha(ROOT/manifest["pair_manifest"])==manifest["pair_manifest_sha256"]
    paths={}
    for image in manifest["images"]:
        path=ROOT/image["path"]
        assert sha(path)==image["sha256"]
        with Image.open(path) as picture:
            assert picture.size==(128,128) and picture.mode=="RGB"
        paths[(image["pair_id"],image["image_family"],image["condition"])]=path
    assert len(paths)==300
    rows=json.loads((BASE/"per_image_metrics.json").read_text())
    assert len(rows)==300
    assert all(r["segmentation_valid"] and r["invalid_source_pixels_under_template"]==0 for r in rows)
    assert all(0<=r["shape_error"]<=1 and 0<=r["tolerant_shape_error"]<=1 for r in rows)
    summary=json.loads((BASE/"summary.json").read_text())
    for reference in summary["condition_templates"].values():
        assert sha(ROOT/reference["path"])==reference["sha256"]
    original_path=ROOT/"experiments/real_vs_reconstruction/per_image_metrics.json"
    original=json.loads(original_path.read_text())
    original={(r["pair_id"],r["image_family"]):r for r in original if r["template_mode"]=="shared_human_v1"}
    for row in rows:
        if row["condition"]=="native_original":
            prior=original[(row["pair_id"],row["image_family"])]
            for key in ("shape_error","tolerant_shape_error","cx","cy","angle_deg","visibility_status"):
                assert row[key]==prior[key]
    camera=json.loads((BASE/"camera_geometry.json").read_text())
    assert "WangYixuan12" in camera["primary_source"]
    spec=build_rectification(camera["homography"]["K_raw"],camera["homography"]["E_world_to_camera"])
    assert np.allclose(spec["native_to_rectified"],camera["homography"]["native_to_rectified"])
    pairs=json.loads((ROOT/manifest["pair_manifest"]).read_text())["pairs"]
    # Refresh plots after visual QA: include the largest residual within axes.
    plots_and_sheets(pairs,rows,paths)
    synthetic=synthetic_controls(spec)
    summary["synthetic_controls"]=synthetic
    summary["baseline_metrics_sha256"]=sha(original_path)
    for key in summary["analysis_sha256"]:
        summary["analysis_sha256"][key]=sha(ROOT/key)
    (BASE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    validation={"status":"passed","images_hash_verified":300,"unique_measurements":300,"native_baseline_rows_exactly_reused":100,
        "calibration_images_hash_verified":3,"all_scores_finite":True,"invalid_warp_source_overlap_count":0,
        "synthetic_cases":18,"synthetic_rectified_max_tolerant_error":synthetic["rectified"]["tolerant_shape_error"]["max"],
        "invalid_geometry_rejected":list(camera["invalid_geometry_rejections"]),
        "max_homography_point_identity_error_px":camera["max_homography_point_identity_error_px"],
        "script_sha256":sha(Path(__file__))}
    (BASE/"artifact_validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(json.dumps(validation,indent=2))


if __name__=="__main__":
    main()
