"""Offline visible-T polygon annotation and strict, image-bound mask imports."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import cv2
import h5py
import numpy as np

SCHEMA = "pusht-manual-visible-mask-v1"
MANIFEST_SCHEMA = "pusht-manual-visible-mask-manifest-v1"
VISIBILITY = {"clear", "partial_occlusion", "mostly_occluded", "absent_or_unclear"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Timestamp must be an ISO string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Invalid timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError("Timestamp needs a timezone")


def valid_polygon(polygon, width, height):
    if not isinstance(polygon, list) or not 3 <= len(polygon) <= 256:
        raise ValueError("Each polygon needs 3 to 256 vertices")
    for point in polygon:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Each vertex must be [x, y]")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in point):
            raise ValueError("Coordinates must be finite numbers")
        if not 0 <= point[0] <= width or not 0 <= point[1] <= height:
            raise ValueError("Vertex outside native image bounds")
    if len({tuple(p) for p in polygon}) != len(polygon):
        raise ValueError("Duplicate vertices are not allowed")
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1])) / 2
    if abs(area) <= 1e-9:
        raise ValueError("Polygon has zero area")
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a, b, c):
        return abs(cross(a,b,c)) <= 1e-9 and min(a[0],b[0])-1e-9 <= c[0] <= max(a[0],b[0])+1e-9 and min(a[1],b[1])-1e-9 <= c[1] <= max(a[1],b[1])+1e-9
    def intersects(a,b,c,d):
        v = [cross(a,b,c),cross(a,b,d),cross(c,d,a),cross(c,d,b)]
        return (v[0]*v[1] < 0 and v[2]*v[3] < 0) or on(a,b,c) or on(a,b,d) or on(c,d,a) or on(c,d,b)
    n = len(polygon)
    for i in range(n):
        for j in range(i+1,n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if intersects(polygon[i],polygon[(i+1)%n],polygon[j],polygon[(j+1)%n]):
                raise ValueError("Polygon self-intersects or self-touches")


def rasterize_polygons(polygons, width, height):
    """Union of simple polygons; rays use strict x crossings at (x+.5,y+.5).

    Vertices use native pixel-boundary coordinates [0,width] x [0,height].
    A rectangle [0,0]..[1,1] includes only pixel (row0,col0). No hidden fill,
    morphology, interpolation or template is used. Separate polygons are ORed;
    nested polygons do not represent holes.
    """
    if type(width) is not int or type(height) is not int or not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError("Invalid native image dimensions")
    if not isinstance(polygons, list) or len(polygons) > 64:
        raise ValueError("Expected at most 64 polygons")
    yy, xx = np.indices((height,width), dtype=float)
    xx += .5
    yy += .5
    mask = np.zeros((height,width), bool)
    for polygon in polygons:
        valid_polygon(polygon,width,height)
        inside = np.zeros_like(mask)
        for a,b in zip(polygon,polygon[1:]+polygon[:1]):
            if a[1] == b[1]:
                continue
            crossing = ((a[1] > yy) != (b[1] > yy)) & (xx < (b[0]-a[0])*(yy-a[1])/(b[1]-a[1])+a[0])
            inside ^= crossing
        mask |= inside
    return mask


def encode_rle(mask):
    counts, value, length = [], False, 0
    for pixel in np.asarray(mask, bool).ravel(order="C"):
        if bool(pixel) == value:
            length += 1
        else:
            counts.append(length)
            value = not value
            length = 1
    counts.append(length)
    return counts


def decode_rle(counts,width,height):
    if not isinstance(counts,list) or not counts or len(counts)>width*height+1:
        raise ValueError("Invalid row-major RLE")
    if any(type(c) is not int or c<0 or (i>0 and c==0) for i,c in enumerate(counts)) or sum(counts)!=width*height:
        raise ValueError("Invalid RLE counts/length")
    return np.repeat(np.arange(len(counts))%2,counts).astype(bool).reshape(height,width)


def validate_export(bundle,manifest, *, artifact_root=None):
    """Strictly validate an export; return {case_id: native bool mask}."""
    if not isinstance(bundle,dict) or bundle.get("schema") != SCHEMA or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("Wrong schema")
    cases=manifest.get("cases")
    if not isinstance(cases,list) or not cases:
        raise ValueError("Manifest cases missing")
    source_manifest_sha=manifest.get("source_manifest_sha256")
    if not isinstance(source_manifest_sha,str) or re.fullmatch(r"[0-9a-f]{64}",source_manifest_sha) is None:
        raise ValueError("Invalid source manifest SHA256")
    original_cases=None
    if artifact_root is not None:
        source_snapshot=Path(artifact_root).resolve()/"source_review_manifest.json"
        if digest(source_snapshot)!=source_manifest_sha:
            raise ValueError("Original review manifest snapshot hash mismatch")
        original=json.loads(source_snapshot.read_text(encoding="utf-8"))
        original_cases={c["case_id"]:c for c in original["cases"]}
    ids=set()
    for case in cases:
        if not isinstance(case,dict) or not isinstance(case.get("case_id"),str) or not case["case_id"] or case["case_id"] in ids:
            raise ValueError("Manifest case IDs must be unique strings")
        ids.add(case["case_id"])
        if type(case.get("frame")) is not int or case["frame"]<0 or any(type(case.get(k)) is not int or not 1<=case[k]<=4096 for k in ("width","height")):
            raise ValueError("Invalid manifest frame/dimensions")
        if any(not isinstance(case.get(k),str) or re.fullmatch(r"[0-9a-f]{64}",case[k]) is None for k in ("source_sha256","image_sha256","rgb_sha256")):
            raise ValueError("Invalid manifest SHA256")
        if not isinstance(case.get("image"),str):
            raise ValueError("Invalid manifest image path")
        if original_cases is not None:
            original_case=original_cases.get(case["case_id"])
            if original_case is None or any(case[key]!=original_case.get(key) for key in ("source_sha256","frame")):
                raise ValueError("Case source/frame differs from original review manifest")
    identity={"source_manifest_sha256":manifest.get("source_manifest_sha256"),"case_ids":[c["case_id"] for c in cases]}
    if manifest.get("manifest_id") != hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest():
        raise ValueError("Manifest identity hash mismatch")
    if bundle.get("manifest_id") != manifest["manifest_id"]:
        raise ValueError("Export belongs to a different manifest")
    reviewer=bundle.get("reviewer")
    if not isinstance(reviewer,str) or not reviewer.strip() or len(reviewer)>100:
        raise ValueError("Reviewer name is required, at most 100 characters")
    timestamp(bundle.get("exported_utc"))
    annotations=bundle.get("annotations")
    if not isinstance(annotations,list) or len(annotations)>len(manifest["cases"]):
        raise ValueError("Invalid annotation list")
    known={c["case_id"]:c for c in manifest["cases"]}
    masks={}
    for annotation in annotations:
        if not isinstance(annotation,dict):
            raise ValueError("Annotation must be an object")
        case_id=annotation.get("case_id")
        if case_id not in known or case_id in masks:
            raise ValueError("Unknown or duplicate case ID")
        case=known[case_id]
        for key in ("source_sha256","image_sha256","rgb_sha256","frame","width","height"):
            if type(annotation.get(key)) is not type(case[key]) or annotation[key] != case[key]:
                raise ValueError(f"Source identity mismatch: {key}")
        if artifact_root is not None:
            root=Path(artifact_root).resolve()
            image=(root/case["image"]).resolve()
            if not image.is_relative_to(root):
                raise ValueError("Archived image path leaves artifact directory")
            if digest(image) != case["image_sha256"]:
                raise ValueError("Archived image hash mismatch")
            bgr=cv2.imread(str(image),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(case["height"],case["width"],3):
                raise ValueError("Archived image dimensions mismatch")
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=case["rgb_sha256"]:
                raise ValueError("Archived decoded RGB hash mismatch")
        if annotation.get("assessability") not in {"assessable","unassessable"} or annotation.get("visibility") not in VISIBILITY:
            raise ValueError("Invalid assessability/visibility enum")
        if type(annotation.get("uncertain")) is not bool or not isinstance(annotation.get("note"),str) or len(annotation["note"])>4000:
            raise ValueError("Invalid uncertainty or note")
        timestamp(annotation.get("updated_utc"))
        polygons=annotation.get("polygons")
        mask=rasterize_polygons(polygons,case["width"],case["height"])
        if annotation["assessability"] == "assessable" and not mask.any():
            raise ValueError("Assessable annotation needs a nonempty visible mask")
        if annotation["assessability"] == "unassessable" and polygons:
            raise ValueError("Unassessable annotation must have no polygons")
        rle=annotation.get("mask_rle")
        if not np.array_equal(mask,decode_rle(rle,case["width"],case["height"])) or rle != encode_rle(mask):
            raise ValueError("Exported RLE differs from polygon rasterization")
        if type(annotation.get("mask_area_px")) is not int or annotation["mask_area_px"] != int(mask.sum()):
            raise ValueError("Mask area mismatch")
        masks[case_id]=mask
    return masks


def build(manifest_path,output,limit=12):
    input_path=Path(manifest_path).resolve()
    source=json.loads(input_path.read_text(encoding="utf-8"))
    if source.get("schema") != "pusht-human-review-v1" or type(limit) is not int or not 1<=limit<=len(source["cases"]):
        raise ValueError("Expected review manifest and valid prefix length")
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/"images").mkdir()
    sources={s["source_id"]:s for s in source["sources"]}
    checked=set()
    cases=[]
    for index,case in enumerate(source["cases"][:limit]):
        origin=sources[case["source_id"]]
        if origin["sha256"] != case["source_sha256"]:
            raise ValueError("Original source identity mismatch")
        path=Path(origin["source"])
        if path not in checked:
            if digest(path)!=origin["sha256"]:
                raise ValueError("Original trajectory hash changed")
            checked.add(path)
        image=(input_path.parent/case["image"]).resolve()
        if not image.is_relative_to(input_path.parent):
            raise ValueError("Image outside review directory")
        bgr=cv2.imread(str(image),cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unreadable image")
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if rgb.shape != (128,128,3):
            raise ValueError("This pilot requires native 128x128 RGB")
        with h5py.File(path,"r") as recording:
            original=recording["observations/images"][case["frame"]]
        if not np.array_equal(rgb,original):
            raise ValueError("Review PNG is not the original RGB frame")
        relative=f"images/case_{index+1:03d}.png"
        shutil.copyfile(image,output/relative)
        cases.append({"case_id":case["case_id"],"source_sha256":case["source_sha256"],"frame":case["frame"],
            "image":relative,"image_sha256":digest(image),"rgb_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(),
            "width":128,"height":128})
    identity={"source_manifest_sha256":digest(input_path),"case_ids":[c["case_id"] for c in cases]}
    manifest={"schema":MANIFEST_SCHEMA,"manifest_id":hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
        "created_utc":datetime.now(timezone.utc).isoformat(),"source_manifest":str(input_path),**identity,
        "selection_policy":f"First {limit} case IDs in the already shuffled review manifest, fixed before annotation; pilot tool subset, not the future 32-mask test or an unbiased sample.",
        "coordinate_convention":"Vertices at pixel boundaries [0,W]x[0,H]; ray parity at centers (x+0.5,y+0.5); polygon union; holes unsupported.",
        "annotations_prefilled":False,"cases":cases}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (output/"source_review_manifest.json").write_bytes(input_path.read_bytes())
    payload={**manifest,"cases":[{**c,"data_url":"data:image/png;base64,"+base64.b64encode((output/c["image"]).read_bytes()).decode()} for c in cases]}
    template=Path(__file__).with_name("manual_mask_template.html").read_text(encoding="utf-8")
    html=template.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (output/"manual_masks.html").write_text(html,encoding="utf-8")
    return {"status":"built","cases":len(cases),"annotations":0,"html":str(output/"manual_masks.html"),"source_rgb_exact":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    builder=sub.add_parser("build")
    builder.add_argument("--manifest",type=Path,required=True)
    builder.add_argument("--output",type=Path,required=True)
    builder.add_argument("--limit",type=int,default=12)
    for command in ("validate","import"):
        target=sub.add_parser(command)
        target.add_argument("--manifest",type=Path,required=True)
        target.add_argument("--annotations",type=Path,required=True)
        if command=="import":
            target.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="build":
        result=build(args.manifest,args.output,args.limit)
    else:
        manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
        bundle=json.loads(args.annotations.read_text(encoding="utf-8"))
        masks=validate_export(bundle,manifest,artifact_root=args.manifest.parent)
        result={"status":"valid","annotations":len(masks),"mask_areas":{k:int(v.sum()) for k,v in masks.items()},"reviewer":bundle["reviewer"],"schema":SCHEMA}
        if args.command=="import":
            args.output.mkdir(parents=True,exist_ok=False)
            ids=list(masks)
            np.savez_compressed(args.output/"visible_masks.npz",case_ids=np.array(ids),masks=np.stack(list(masks.values())) if ids else np.empty((0,128,128),bool))
            (args.output/"annotations.json").write_bytes(args.annotations.read_bytes())
            (args.output/"validation.json").write_text(json.dumps({**result,"export_sha256":digest(args.annotations),"manifest_sha256":digest(args.manifest)},indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
