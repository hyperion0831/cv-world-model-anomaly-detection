"""Build a portable, offline human-review queue; never fabricate annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from datetime import datetime, timezone

import h5py
import numpy as np

from .analyze import save_rgb
from .segmentation import segment_t

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "pusht-human-review-v1"


def build_review(candidates, output, seed=2271):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "assets"
    assets.mkdir()
    by_source = {}
    for item in candidates:
        source = str(Path(item["source"]).resolve())
        by_source.setdefault(source, []).append(item)
    cases = []
    sources = []
    for source, items in by_source.items():
        path = Path(source)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for item in items:
            for hash_key in ("source_sha256", "trajectory_sha256"):
                if hash_key in item and item[hash_key] != digest:
                    raise ValueError(f"Candidate refers to an outdated recording hash: {source}")
        source_id = digest[:20]
        with h5py.File(path, "r") as data:
            if not data.attrs.get("complete", False):
                raise ValueError(f"Recording is not complete: {source}")
            frames = data["observations/images"][:]
            metadata = json.loads(data.attrs.get("metadata_json", "{}"))
            timestamps = data["observations/timestamp_unix"][:]
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not len(frames):
            raise ValueError("Expected a nonempty sequence of RGB uint8 observations")
        if timestamps.shape != (len(frames),) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
            raise ValueError("Invalid or decreasing image timestamps")
        source_type = items[0].get("source_type", metadata.get("source_type", "human_operated_recording"))
        if any(item.get("source_type", source_type) != source_type for item in items):
            raise ValueError("Candidates disagree about recording provenance")
        if metadata.get("source_type") and metadata["source_type"] != source_type:
            raise ValueError("Candidate provenance differs from recorded metadata")
        sources.append({"source_id": source_id, "source": source, "sha256": digest, "frame_count": len(frames), "source_type": source_type, "metadata": metadata})
        required = {0}
        merged = {}
        for item in items:
            if type(item["frame"]) is not int:
                raise ValueError("Candidate frame must be an integer, not a boolean or fractional value")
            index = item["frame"]
            if not 0 <= index < len(frames):
                raise ValueError(f"Frame out of range: {source}, {index}")
            merged.setdefault(index, {**item, "reasons": []})["reasons"].append(item.get("reason", "manual_selection"))
            required.update([max(0, index - 1), index, min(len(frames) - 1, index + 1)])
        for index in sorted(required):
            save_rgb(assets / f"{source_id}_{index:04d}.png", frames[index])
        for index, item in merged.items():
            rgb = frames[index].copy()
            segmentation = segment_t(rgb)
            tint = np.zeros_like(rgb)
            tint[:] = (40, 240, 140)
            mask = segmentation["mask"]
            rgb[mask] = np.rint(.55 * rgb[mask] + .45 * tint[mask]).astype(np.uint8)
            overlay = f"assets/{source_id}_{index:04d}_segmentation.png"
            save_rgb(output / overlay, rgb)
            cases.append({"case_id": f"{source_id}:{index}", "source_id": source_id, "frame": index, "source_sha256": digest, "source_type": source_type, "scenario": item.get("scenario", metadata.get("scenario", path.parent.name)), "selection_reasons": sorted(set(item["reasons"])), "image": f"assets/{source_id}_{index:04d}.png", "previous_image": f"assets/{source_id}_{max(0, index - 1):04d}.png", "next_image": f"assets/{source_id}_{min(len(frames) - 1, index + 1):04d}.png", "reference_image": f"assets/{source_id}_0000.png", "segmentation_image": overlay, "elapsed_seconds": float(timestamps[index] - timestamps[0]), "segmentation_flags": segmentation["flags"], "segmented_area_px": segmentation["area"]})
    if not cases:
        raise ValueError("No cases to review")
    random.Random(seed).shuffle(cases)
    manifest = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "shuffle_seed": seed, "selection_policy": "Mixed time coverage and algorithm-selected review candidates; not an unbiased test set. Labels intentionally blank.", "sources": sources, "cases": cases}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    template = (Path(__file__).parent / "review_template.html").read_text(encoding="utf-8")
    embedded = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (output / "review.html").write_text(template.replace("REVIEW_MANIFEST_JSON", embedded), encoding="utf-8")
    return output / "review.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, action="append", default=[])
    parser.add_argument("--recording", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = []
    for path in args.candidates:
        obj = json.loads(path.read_text(encoding="utf-8"))
        candidates.extend(obj if isinstance(obj, list) else obj["candidates"])
    for path in args.recording:
        if path.is_dir():
            path /= "trajectory.hdf5"
        with h5py.File(path, "r") as data:
            count = len(data["observations/images"])
        indices = range(count) if count <= 30 else np.unique(np.linspace(0, count - 1, 15).astype(int))
        candidates.extend({"source": str(path), "frame": int(i), "reason": "all_frames" if count <= 30 else "time_stratified"} for i in indices)
    print(build_review(candidates, args.output.resolve()), flush=True)


if __name__ == "__main__":
    main()
