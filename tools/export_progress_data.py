"""Export frozen scorer outputs without inference or modifying source files.

The public package contains data and usage notes. Export provenance and checks
are written separately, outside the public package. Existing outputs are refused.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import pickletools
import shutil
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "experiments/temporal_scorer"
RUN = SCORER / "runs/20260927_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def close(a, b) -> bool:
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10)


def export_data(output: Path, validation: Path) -> dict:
    output, validation = output.resolve(), validation.resolve()
    if output.exists() or validation.exists():
        raise FileExistsError("Refusing to overwrite an existing output or validation receipt")
    if output.resolve() in validation.resolve().parents:
        raise ValueError("Validation receipt must stay outside the public data folder")
    inputs = [RUN / "evaluation.json", RUN / "history.csv", RUN / "test_predictions.csv",
              RUN / "assessment/stratified_evaluation.json", RUN / "training_config.json",
              RUN / "assessment/application_manifest.json", RUN / "best.pt", SCORER / "model.py",
              SCORER / "dataset_v1/dataset.npz", SCORER / "dataset_v1/samples.json",
              SCORER / "dataset_v1/dataset_manifest.json"]
    application = read_json(RUN / "assessment/application_manifest.json")
    state_files = sorted((SCORER / "states").glob("*.csv"))
    assert len(state_files) == 15 and len(application["clips"]) == 13
    inputs += state_files
    for clip, spec in application["clips"].items():
        inputs += [RUN / "assessment/applications" / clip / "frame_scores.csv",
                   ROOT / Path(spec["source_metrics"])]
    source_hashes = {relative(path): sha(path) for path in inputs}
    output.mkdir(parents=True)
    entries: list[dict] = []

    def register(destination: Path, sources: list[Path], operation: str):
        entries.append({"path": destination.relative_to(output).as_posix(),
                        "sha256": sha(destination), "bytes": destination.stat().st_size,
                        "operation": operation,
                        "sources": [{"path": relative(p), "sha256": source_hashes[relative(p)]}
                                    for p in sources]})

    def copy(source: Path, name: str):
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        assert sha(destination) == source_hashes[relative(source)]
        register(destination, [source], "byte_identical_copy")

    def write_text(name: str, content: str, sources: list[Path], operation: str):
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        register(destination, sources, operation)

    def write_csv(name: str, rows: list[dict], sources: list[Path]):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        # A BOM allows spreadsheet software to show Chinese headings correctly.
        write_text(name, "\ufeff" + stream.getvalue(), sources, "derived_index_or_summary")

    for source, destination in [
        (RUN / "evaluation.json", "results/evaluation.json"),
        (RUN / "assessment/stratified_evaluation.json", "results/stratified_evaluation.json"),
        (RUN / "test_predictions.csv", "results/test_predictions.csv"),
        (RUN / "history.csv", "training/history.csv"),
        (SCORER / "dataset_v1/dataset.npz", "samples/dataset.npz"),
        (SCORER / "dataset_v1/samples.json", "samples/samples.json"),
        (RUN / "best.pt", "model/best.pt"), (SCORER / "model.py", "model/model.py"),
    ]:
        copy(source, destination)

    config_source = RUN / "training_config.json"
    config = read_json(config_source)
    original_dataset_path = config["dataset_path"]
    config["dataset_path"] = "../samples/dataset.npz"
    write_text("training/training_config.json", json.dumps(config, indent=2, ensure_ascii=False) + "\n",
               [config_source], "dataset_path_only_rewritten_relative_to_training_config")
    restored = dict(config)
    restored["dataset_path"] = original_dataset_path
    assert restored == read_json(config_source)

    state_rows = {}
    for source in state_files:
        copy(source, "poses/" + source.name)
        state_rows[source.stem] = {int(row["frame"]): row for row in read_csv(source)}

    evaluation = read_json(RUN / "evaluation.json")
    stratified = read_json(RUN / "assessment/stratified_evaluation.json")
    samples = read_json(SCORER / "dataset_v1/samples.json")
    data = np.load(SCORER / "dataset_v1/dataset.npz", allow_pickle=False)
    assert sha(SCORER / "dataset_v1/dataset.npz") == evaluation["dataset_sha256"]
    seen = set()
    split_counts = Counter()
    for sample in samples:
        split, index = sample["split"], sample["sample_index"]
        assert (split, index) not in seen
        seen.add((split, index))
        split_counts[split] += 1
        for metadata, suffix in [("sequence_id", "groups"), ("label", "labels"),
                                 ("kind", "kinds"), ("severity", "severities"),
                                 ("start_frame", "starts")]:
            assert sample[metadata] == data[f"{split}_{suffix}"][index]
        assert sample["end_frame"] == sample["start_frame"] + 4
        assert data[f"{split}_states"][index].shape == (5, 3)
        assert np.isfinite(data[f"{split}_states"][index]).all()
        if sample["label"] == 1:
            original = np.asarray([[float(state_rows[sample["sequence_id"]][frame][key])
                                    for key in ["cx_px", "cy_px", "angle_deg"]]
                                   for frame in range(sample["start_frame"], sample["end_frame"] + 1)],
                                  dtype=np.float32)
            assert np.array_equal(original, data[f"{split}_states"][index])
    for split in ["train", "validation", "test"]:
        assert split_counts[split] == len(data[f"{split}_labels"]) == config["splits"][split]["n"]
        assert {idx for sp, idx in seen if sp == split} == set(range(split_counts[split]))

    predictions = read_csv(RUN / "test_predictions.csv")
    test_samples = {s["sample_index"]: s for s in samples if s["split"] == "test"}
    assert len(predictions) == split_counts["test"]
    assert {int(row["window_index"]) for row in predictions} == set(test_samples)
    mapping = []
    for row in predictions:
        idx = int(row["window_index"])
        sample = test_samples[idx]
        assert row["source_group"] == sample["sequence_id"]
        assert row["kind"] == sample["kind"] and int(row["label"]) == sample["label"]
        mapping.append({"window_index": idx, "source_group": sample["sequence_id"],
                        "start_frame": sample["start_frame"], "end_frame": sample["end_frame"],
                        "label": sample["label"], "kind": sample["kind"],
                        "severity": sample["severity"],
                        "pose_csv": "../poses/" + sample["sequence_id"] + ".csv"})
    write_csv("samples/samples_test_mapping.csv", mapping,
              [SCORER / "dataset_v1/samples.json", RUN / "test_predictions.csv"])
    recomputed = {}
    for method, score_column, predicted_column in [
        ("network", "consistency_score", "prediction_consistent"),
        ("baseline", "baseline_score", "baseline_prediction_consistent")]:
        threshold = evaluation[method]["test"]["threshold"]
        labels = np.asarray([int(row["label"]) for row in predictions])
        predicted = np.asarray([int(row[predicted_column]) for row in predictions])
        scores = np.asarray([float(row[score_column]) for row in predictions])
        assert np.array_equal(predicted, scores >= threshold)
        ba = 0.5 * (np.mean(predicted[labels == 1] == 1) + np.mean(predicted[labels == 0] == 0))
        assert close(ba, evaluation[method]["test"]["balanced_accuracy"])
        recomputed[method] = float(ba)

    summary = []
    for method in ["network", "baseline"]:
        for split in ["validation", "test"]:
            result = evaluation[method][split]
            summary.append({"evaluation_set": split + "_moderate_large", "method": method,
                            **{key: result[key] for key in ["n", "threshold", "auroc_consistency_positive",
                                                          "balanced_accuracy", "original_false_alarm_rate",
                                                          "corruption_detection_recall"]}})
        for kind, result_pair in stratified["mild_sensitivity"].items():
            result = result_pair[method]
            summary.append({"evaluation_set": "test_mild_" + kind, "method": method,
                            **{key: result[key] for key in ["n", "threshold", "auroc_consistency_positive",
                                                          "balanced_accuracy", "original_false_alarm_rate",
                                                          "corruption_detection_recall"]}})
    write_csv("results/result_summary.csv", summary,
              [RUN / "evaluation.json", RUN / "assessment/stratified_evaluation.json"])

    clip_rows = []
    for clip, spec in application["clips"].items():
        score_source = RUN / "assessment/applications" / clip / "frame_scores.csv"
        metrics_source = ROOT / Path(spec["source_metrics"])
        assert sha(metrics_source) == spec["source_metrics_sha256"]
        copy(score_source, f"generated_scores/{clip}/frame_scores.csv")
        copy(metrics_source, f"generated_scores/{clip}/metrics.csv")
        scores, metrics = read_csv(score_source), read_csv(metrics_source)
        assert len(scores) == len(metrics) == spec["frame_count"]
        available = flagged = penalized = 0
        for score, metric in zip(scores, metrics, strict=True):
            assert score["frame"] == metric["frame"]
            assert close(score["shape_residual"], metric["shape_error"])
            assert int(score["shape_penalty"]) == int(float(score["shape_residual"]) > 0.1)
            penalized += int(score["shape_penalty"])
            if score["motion_score"]:
                available += 1
                assert score["motion_status"] == "available"
                assert int(score["frame"]) >= 4
                assert close(score["motion_penalty"], 1 - float(score["motion_score"]))
                assert int(score["motion_flag"]) == int(float(score["motion_score"]) < application["motion_threshold"])
                flagged += int(score["motion_flag"])
            else:
                assert score["motion_flag"] == "" and score["motion_penalty"] == ""
        assert available == spec["motion_scored_windows"]
        assert flagged == spec["motion_flagged_windows"]
        assert penalized == spec["shape_penalized_frames"]
        clip_rows.append({"clip": clip,
                          "source_type": "manual_model_generated" if clip.startswith("human_clip") else "scripted_model_generated",
                          "frames": len(scores), "motion_scored_windows": available,
                          "motion_unavailable_frames": len(scores) - available,
                          "motion_flagged_windows": flagged, "shape_penalized_frames": penalized,
                          "motion_coverage_of_candidate_windows": spec["motion_coverage"],
                          "data_folder": "../generated_scores/" + clip})
    write_csv("results/clip_summary.csv", clip_rows,
              [RUN / "assessment/application_manifest.json"] +
              [RUN / "assessment/applications" / clip / "frame_scores.csv" for clip in application["clips"]])

    # Read pickle strings without deserializing the checkpoint or importing torch.
    metadata_strings = []
    with zipfile.ZipFile(RUN / "best.pt") as archive:
        for name in archive.namelist():
            if name.endswith("data.pkl"):
                metadata_strings = [value for op, value, _ in pickletools.genops(archive.read(name))
                                    if op.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}]
    absolute_checkpoint_paths = [s for s in metadata_strings if isinstance(s, str) and ":\\" in s]
    assert absolute_checkpoint_paths == [original_dataset_path]
    assert sha(RUN / "best.pt") == application["checkpoint_sha256"]

    notes = '''# 数据说明

这里放的是我们第一版五帧打分网络用到的数据、训练记录和评分结果，实验日期为 2026-09-27。

## 先看哪些文件

看总体结果，打开 `results/result_summary.csv`；想看每个样本的分数，打开 `results/test_predictions.csv`。录像中的分数在 `generated_scores/`。

| 文件 | 里面是什么 |
|---|---|
| `results/result_summary.csv`、`results/test_predictions.csv` | GRU 与 baseline 的结果汇总、逐样本分数 |
| `results/clip_summary.csv` | 13 段生成录像各有多少窗口打了分、多少触发了提示 |
| `generated_scores/<clip>/frame_scores.csv`、`metrics.csv` | 每帧的形状和运动分数，以及位置、角度、面积等 CV 测量；按 `frame` 对应 |
| `training/history.csv`、`training_config.json` | 100 轮训练的记录和训练设置，两个文件都在 `training/` 下 |
| `samples/dataset.npz`、`samples.json` | 网络实际用到的样本，以及每个样本来自哪段录像、改过哪些值；都在 `samples/` 下 |
| `poses/*.csv` | 从 15 段官方真实录像中提取的位置、角度和测量质量标记 |
| `model/best.pt`、`model.py` | 训练好的权重和网络代码，都在 `model/` 下 |

## 数据怎么来的

我们先用 CV 提取 T 的位置和角度，再把连续五帧组成一个样本。每帧是 `(cx_px, cy_px, angle_deg)`，五帧对应四次相邻变化。坐标来自居中裁剪、缩放后的 128×128 图像，x 向右、y 向下，角度以度为单位、顺时针为正。网络只看 T 的状态，没有输入机器人动作。

我们按整段录像划分数据：官方 train 0–7 用于训练，8–9 用于验证，val 0–4 用于测试。训练、验证、测试分别有 2028、364、1500 个样本，正负各半。这五段 val 之前已用于探索，不是全新的盲测集。

`label=1` 是从真实录像提取的原序列；`label=0` 是程序修改位置、角度或加噪声后的序列。`kind` 中的 `positive`、`single_position`、`single_angle`、`noise` 分别对应这四种情况。主实验使用 moderate / large 扰动，小扰动结果另放在 `results/stratified_evaluation.json`，不在 NPZ 或 `test_predictions.csv` 的测试样本里。标签没有经过人工标注，测试成绩反映的是区分这些合成扰动的能力，还不能当作识别真实物理错误的准确率。

## 测试分数怎么看

`test_predictions.csv` 中，`consistency_score` 是 GRU 分数，`baseline_score` 是运动突跳规则的分数。GRU 从五帧的位置、角度变化中学习打分；baseline 计算同样五帧的一阶、二阶差分，用训练集原序列确定尺度，再按固定公式打分。两种分数都是越高越接近原序列。

`prediction_consistent` 和 `baseline_prediction_consistent` 为 1，表示达到各自的阈值。阈值由验证集选出，分别约为 0.6579 和 0.3918，完整值及评价结果见 `results/evaluation.json`。这轮测试的 balanced accuracy：GRU 为 0.845333，baseline 为 0.912；小位置扰动下，GRU 为 0.501333。

## 录像里的分数怎么看

`generated_scores/` 的 13 段录像都由世界模型生成。`human_clip` 表示手动操作模型录制，`scripted_batch` / `stress_batch` 表示脚本操作录制。

视频 02 和 03 是 `scripted_batch_v2_20260922__ep0_s42_left_horizontal` 的原画面和评分画面。约 1.3–4 秒能看到夹爪接触 T、T 转动，随后夹爪撤开。这是生成画面中看到的现象，没有真实受力数据。

`06_形状扣分示例.mp4` 展示另一段生成录像 `stress_batch_v2_20260922__ep0_s43_bilateral_inward_then_hold` 的连续第 0–170 帧。初始 T 后来变成长条、L 形，画面直接显示本帧是否扣 1 分。第 96、152 帧的残差约为 0.5747、0.3977，都触发形状扣分；这两帧的 GRU 窗口未评分。完整测量和评分在 `generated_scores/` 的同名目录。

`frame_scores.csv` 每行对应一帧：

| 字段 | 怎么读 |
|---|---|
| `frame` | 从 0 开始的帧号；运动分数对应 `[frame-4, frame]` 这五帧 |
| `shape_residual` | 固定 T 模板对齐后的 1−IoU，越大表示轮廓差异越大 |
| `shape_penalty` | 有效残差 > 0.1 时为 1，否则为 0；残差缺失则留空 |
| `pose_usable`、`pose_flags` | 这一帧的位置、角度能否用于运动评分，以及筛选原因 |
| `motion_score`、`motion_penalty` | 网络分数，以及 1−分数 |
| `motion_flag` | 分数低于 GRU 阈值时为 1，提示我们检查这一段 |
| `motion_status` | `available` 为已评分；`need_five_observations` 为不足五帧；其他状态说明窗口为什么没打分 |

**留空就是没打分，不是 0 分，也不表示正常。**开头四帧还凑不齐五帧。后面即使帧数够了，只要五帧中有位置、角度没通过质量筛选，或帧号不连续，也会跳过。包内视频的第 18–44 帧就是因质量筛选没有运动分数，这使我们暂时无法用它评价完整的推动过程。`clip_summary.csv` 中的 coverage 按候选五帧窗口数 N−4 计算。

当前质量筛选要求：分割有效，位置、角度数值有效，分割面积至少 40 像素，主体连通域占比至少 0.9，形状残差不超过 0.2，没有触边或橙色重叠遮挡提示。`poses/` 用 `state_valid` / `invalid_reason` 记录是否通过及原因。这里的 0.2 用来筛选位姿；形状扣分用的是 0.1。形状残差也会受遮挡、分割和拟合影响，0.1 目前是经验阈值。

想查原始测量，看同目录的 `metrics.csv`：`cx_px / cy_px / angle_deg` 是位置和角度，`segmented_area_px` 是面积，`shape_error` 对应 `shape_residual`，`elapsed_seconds` 是录制时间。遮挡和测量提示见 `possible_occlusion`、`visibility_status`、`measurement_status`、`review_flags`。

## 读取样本和调用网络

`dataset.npz` 中的 `train_states / validation_states / test_states` 是 `(N,5,3)` 数组，三列依次是 x、y、angle。对应的 `*_labels / *_groups / *_kinds / *_severities / *_starts` 记录标签、来源和扰动信息。原始位姿在 `poses/`，修改后的负样本在 NPZ 中。

`test_predictions.csv` 的 `window_index` 对应 `test_states` 的下标，通过 `samples/samples_test_mapping.csv` 可以找到源录像和帧范围。`samples.json` 的 `sample_index` 是各自 split 的下标，`start_frame / end_frame` 是源录像首尾帧，包含两端；下标和帧号都从 0 开始。`edited_frame` 指窗口内改了哪一帧，-1 表示整段加噪声；`edited_axis` 的 0 / 1 / 2 对应 x / y / angle。

网络是 7 维相对位姿和变化量输入、隐藏维度 32 的 GRU，再接线性层和 sigmoid，共 3969 个参数。原环境为 Python 3.11、NumPy 1.26.4、PyTorch 2.7.1。在这个目录运行下面的代码，可以用 CPU 给前十个测试样本打分：

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("model").resolve()))
from model import score_windows

data = np.load("samples/dataset.npz", allow_pickle=False)
scores = score_windows("model/best.pt", data["test_states"][:10])
print(scores)
```

换成自己的数据时，输入可以是 `(5,3)` 或 `(N,5,3)`，列顺序、坐标和角度单位与上面相同。先筛选位姿，再调用模型；这个函数不会补齐缺失值。输出是一个分数或 N 个分数。包内测试分数来自 GPU 评价，录像分数来自 CPU 评分，复算时可能有浮点差异。

数据和权重沿用原实验文件，两个 summary 表和 `samples_test_mapping.csv` 是为方便查看整理的。训练配置中的数据路径改成了 `../samples/dataset.npz`，相对于配置文件；权重里保存的旧路径不影响上面的调用。
'''
    write_text("数据说明.md", notes, inputs[:11], "authored_usage_and_schema_notes")
    source_unchanged = all(sha(ROOT / name) == digest for name, digest in source_hashes.items())
    assert source_unchanged
    actual_files = sorted(p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file())
    assert actual_files == sorted(entry["path"] for entry in entries)
    assert all(sha(output / entry["path"]) == entry["sha256"] for entry in entries)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "operation": "frozen_output_export_no_training_or_inference", "device": "cpu_file_io_numpy",
        "output": relative(output), "exporter_sha256": sha(Path(__file__)),
        "source_files_unchanged": source_unchanged, "source_hashes": source_hashes,
        "checks": {"sample_metadata_matches_npz": True, "all_positive_windows_match_pose_csv": True,
                   "test_predictions_match_sample_index": True,
                   "test_balanced_accuracy_recomputed": recomputed,
                   "generated_score_metric_rows_and_residuals_match": True,
                   "generated_flags_penalties_and_summary_match": True,
                   "training_config_only_dataset_path_changed": True,
                   "checkpoint_byte_identical": True},
        "split_sample_counts": dict(split_counts), "state_csv_count": len(state_files),
        "generated_clip_count": len(clip_rows),
        "generated_frames": sum(row["frames"] for row in clip_rows),
        "generated_scored_windows": sum(row["motion_scored_windows"] for row in clip_rows),
        "file_count": len(entries), "total_bytes": sum(entry["bytes"] for entry in entries),
        "checkpoint_absolute_metadata_paths": absolute_checkpoint_paths,
        "files": entries,
    }
    validation.parent.mkdir(parents=True, exist_ok=True)
    validation.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    report = export_data(args.output, args.validation)
    print(json.dumps({key: report[key] for key in ["status", "file_count", "total_bytes",
                                                  "split_sample_counts", "generated_frames",
                                                  "generated_scored_windows"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
