"""Export rule-selected image windows and exact actions as weakly labeled data. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolve(path, base):
    path = Path(path)
    return (path if path.is_absolute() else base / path).resolve()


def export(manifest_path, output, select_ids=None):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = load_json(manifest_path)
    if manifest.get("schema") != "deformation-candidate-windows-v1":
        raise ValueError("Unexpected candidate manifest schema")
    windows = manifest["windows"]
    if manifest["count"] != len(windows) or len({w["id"] for w in windows}) != len(windows):
        raise ValueError("Candidate count or IDs are inconsistent")
    selection = None
    if select_ids is not None:
        selection_path = Path(select_ids).resolve()
        requested = load_json(selection_path)
        if not isinstance(requested, list) or not all(isinstance(value, str) for value in requested):
            raise ValueError("Selection must be a JSON array of window IDs")
        if len(set(requested)) != len(requested):
            raise ValueError("Duplicate IDs in selection")
        unknown = set(requested) - {item["id"] for item in windows}
        if unknown:
            raise ValueError(f"Unknown selected IDs: {sorted(unknown)}")
        selected = set(requested)
        windows = [item for item in windows if item["id"] in selected]
        selection = dict(path=str(selection_path), sha256=sha(selection_path), requested_ids=requested,
                         exported_ids=[item["id"] for item in windows])
    shapes = {"rgb": ((5, 128, 128, 3), np.uint8), "masks": ((5, 128, 128), np.bool_),
              "normalized_actions": ((4, 4), np.float32), "world_actions": ((4, 4), np.float32),
              "residuals": ((5,), np.float64), "gains": ((5,), np.float64)}
    batches = {key: [] for key in shapes}
    metadata, hashes, score_cache = [], {}, {}
    for item in windows:
        indices, action_indices = item["frame_indices"], item["action_indices"]
        if (len(indices) != 5 or not all(type(i) is int for i in indices) or indices[0] < 0
            or indices != list(range(indices[0], indices[0]+5)) or action_indices != indices[:-1]
            or item["kind"] != "rule_generated_candidate"):
            raise ValueError(f"Invalid five-frame/four-action window: {item['id']}")
        trajectory = resolve(item["trajectory"], manifest_path.parent)
        scores_path = resolve(item["frame_scores"], manifest_path.parent)
        if scores_path not in score_cache:
            score_cache[scores_path] = load_json(scores_path)
        all_rows = score_cache[scores_path]
        rows = [all_rows[i] for i in indices]
        if ([r["step"] for r in rows] != indices or not all(r["valid"] for r in rows)
            or not rows[-1].get("negative_candidate", False)
            or sum(bool(r.get("negative_candidate", False)) for r in rows[-3:]) < 2):
            raise ValueError(f"Source scores do not satisfy manifest rule: {item['id']}")
        with h5py.File(trajectory, "r") as data:
            if not bool(data.attrs["complete"]) or data.attrs["action_alignment"] != "images[i] -- actions[i] --> images[i+1]":
                raise ValueError(f"Incomplete or misaligned source: {trajectory}")
            count = len(data["observations/images"])
            if (len(data["actions"]) != count-1 or len(data["normalized_actions"]) != count-1
                or len(data["sam/masks"]) != count or len(all_rows) != count or indices[-1] >= count):
                raise ValueError(f"Source frame/action counts disagree: {trajectory}")
            context_indices = data["source/context_frame_indices"][:].tolist()
            if str(data.attrs["source_hdf5"]) != item["source_hdf5"] or context_indices != item["source_context_frame_indices"]:
                raise ValueError("Source provenance differs from manifest")
            start, stop = indices[0], indices[-1]+1
            arrays = dict(rgb=data["observations/images"][start:stop], masks=data["sam/masks"][start:stop],
                          normalized_actions=data["normalized_actions"][start:stop-1], world_actions=data["actions"][start:stop-1],
                          residuals=np.asarray([r["residual"] for r in rows], dtype=np.float64),
                          gains=np.asarray([r["gain"] for r in rows], dtype=np.float64))
        for key, (shape, dtype) in shapes.items():
            if arrays[key].shape != shape or arrays[key].dtype != np.dtype(dtype) or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Unexpected shape/dtype/value for {key}: {item['id']}")
            batches[key].append(arrays[key])
        if not np.array_equal(arrays["residuals"], item["residuals"]) or not np.array_equal(arrays["gains"], item["gains"]):
            raise ValueError("Manifest measurements changed from source scores")
        for path in (trajectory, scores_path):
            if path not in hashes:
                hashes[path] = sha(path)
        metadata.append(dict(item, array_index=len(metadata), trajectory=str(trajectory), frame_scores=str(scores_path),
                             trajectory_sha256=hashes[trajectory], frame_scores_sha256=hashes[scores_path],
                             source_group=item["source_hdf5"], trajectory_group=str(trajectory),
                             weak_anomaly_label=1, visual_review=item.get("visual_review", "pending")))
    arrays = {key: np.stack(batches[key]) if batches[key] else np.empty((0, *shape), dtype=dtype)
              for key, (shape, dtype) in shapes.items()}
    arrays["weak_anomaly_label"] = np.ones(len(windows), dtype=np.int8)
    output.mkdir(parents=True, exist_ok=False)
    archive_path = output / "negative_windows.npz"
    with archive_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(archive_path, allow_pickle=False) as saved:
        for key, array in arrays.items():
            if saved[key].dtype != array.dtype or not np.array_equal(saved[key], array):
                raise ValueError(f"Archive roundtrip changed {key}")
    receipt = dict(schema="deformation-weak-image-windows-v1", status="complete", count=len(windows),
                   original_manifest_count=manifest["count"], selection=selection,
                   input_manifest=str(manifest_path), input_manifest_sha256=sha(manifest_path),
                   archive_sha256=sha(archive_path), label_kind="rule_generated_candidate", visual_review="pending",
                   rule=manifest["rule"], candidate_gain_threshold=manifest["candidate_gain_threshold"],
                   fields={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()},
                   grouping="source_group is the exact original source_hdf5 identifier; keep each source_group in one fold",
                   samples=metadata)
    (output / "metadata.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output / "README.md").write_text(
        f"# 形变候选窗口\n\n共 {len(windows)} 个五帧窗口，"
        + (f"按明确的 ID 清单从原有 {manifest['count']} 个候选中选择，保留原清单顺序。选择文件、SHA256 与 ID 见 metadata.json。\n\n"
           if selection is not None else "包含清单中的全部规则候选。\n\n")
        +
        "`negative_windows.npz` 保存原始 RGB、SAM mask、四步归一化动作和世界坐标动作，以及逐帧残差与增加量；"
        "数组第 0 维的顺序对应 `metadata.json` 的 samples。图像像素与动作数值保留原值。\n\n"
        "`weak_anomaly_label=1` 表示由 SAM 残差规则筛出的候选异常。复核状态保存在 metadata，当前为 pending。"
        "筛选条件为五帧均有效、末帧为候选且末三帧至少两帧为候选。\n\n"
        "每个样本记录原始轨迹、帧号、动作索引、上下文和文件 SHA256。相邻窗口可能重叠；"
        "划分训练与测试时，同一 source_group 的窗口放在同一组。\n\n"
        "这份数据是图像与动作窗口；五帧 GRU 所需的位置、角度需另行提取。\n", encoding="utf-8")
    return dict(output=str(output), count=len(windows), archive_sha256=receipt["archive_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select-ids", type=Path, help="optional JSON array of explicit window IDs; preserves manifest order")
    args = parser.parse_args()
    print(json.dumps(export(args.manifest, args.out, args.select_ids), ensure_ascii=False))
