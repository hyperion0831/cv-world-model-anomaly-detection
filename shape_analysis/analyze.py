"""Analyze a saved trajectory without running or changing the world model."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import uuid

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .geometry import TTemplate, calibrate_template, fit_pose
from .metrics_v2 import measure_shape
from .segmentation import ColorConfig, config_dict, contact_flags, segment_t

ROOT = Path(__file__).resolve().parents[1]


def save_rgb(path, rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    encoded.tofile(str(path))


def annotated_frame(rgb, mask, fitted, row):
    scale = 4
    h, w = rgb.shape[:2]
    plain = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    overlay = plain.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, [contour * scale + scale // 2 for contour in contours], -1, (50, 230, 150), 2)
    if fitted is not None:
        corners = np.rint(np.asarray(fitted["vertices"]) * scale + scale / 2).astype(np.int32)
        cv2.polylines(overlay, [corners], True, (255, 210, 60), 2, cv2.LINE_AA)
        for index, point in enumerate(corners):
            cv2.circle(overlay, tuple(point), 3, (255, 255, 255), -1)
            cv2.putText(overlay, str(index + 1), tuple(point + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    canvas = np.full((h * scale + 164, w * scale * 2 + 48, 3), (16, 24, 37), dtype=np.uint8)
    canvas[56:56 + h * scale, 16:16 + w * scale] = plain
    canvas[56:56 + h * scale, 32 + w * scale:32 + w * scale * 2] = overlay
    def label(text, x, y, color=(235, 242, 250), size=0.62):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    label(f"Frame {row['frame']} | Original", 16, 33)
    label("Green: segmented T | Yellow: fixed template", 32 + w * scale, 33, size=0.52)
    score = "unavailable" if row["shape_error"] is None else f"{row['shape_error']:.4f}"
    angle = "unavailable" if row["angle_deg"] is None else f"{row['angle_deg']:.1f} deg"
    label(f"Shape residual (1-IoU): {score}    Rotation: {angle}", 16, h * scale + 86)
    boundary = row.get("boundary_p95_px")
    tolerant = row.get("tolerant_shape_error")
    label(f"Boundary p95: {boundary:.2f} px | Residual beyond 1 px: {tolerant:.4f}" if boundary is not None and tolerant is not None else "Boundary / tolerance diagnostics unavailable", 16, h * scale + 113, (163, 184, 209), 0.50)
    label("REVIEW: " + row["review_flags"] if row["review_flags"] else "Descriptive measurement; no anomaly threshold has been calibrated.", 16, h * scale + 144, (255, 197, 110) if row["review_flags"] else (163, 184, 209), 0.46)
    return canvas


def make_chart(rows, output):
    indices = np.array([r["frame"] for r in rows])
    numeric = lambda key: np.array([np.nan if r[key] is None else r[key] for r in rows])
    error, angle, area = numeric("shape_error"), numeric("angle_deg"), numeric("area_change_pct")
    finite = np.isfinite(angle)
    if finite.any():
        angle[finite] = np.rad2deg(np.unwrap(np.deg2rad(angle[finite])))
        angle -= angle[np.flatnonzero(finite)[0]]
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 9.5), sharex=True, constrained_layout=True)
    axes[0].plot(indices, error, "o-", color="#267c9b", ms=4, label="1 - IoU after rigid alignment")
    if "tolerant_shape_error" in rows[0]:
        axes[0].plot(indices, numeric("tolerant_shape_error"), "s-", color="#b57828", ms=3, label="Residual beyond 1-pixel tolerance")
    review = np.array([bool(r["review_flags"]) for r in rows])
    if review.any():
        axes[0].scatter(indices[review], error[review], s=48, facecolors="none", edgecolors="#c45e16", label="Contact / quality review")
    axes[0].set_ylabel("Shape residual\n(lower = closer fit)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="best", fontsize=9)
    axes[0].set_title("Fixed-size T template: movement and shape measured separately")
    if "boundary_p95_px" in rows[0]:
        axes[1].plot(indices, numeric("boundary_p95_px"), "o-", color="#cb526b", ms=4)
    axes[1].set_ylabel("Boundary distance\np95 (pixels)")
    axes[2].plot(indices, angle, "o-", color="#7b5ab4", ms=4)
    axes[2].set_ylabel("Rotation from\nfirst fitted frame (deg)")
    axes[3].plot(indices, area, "o-", color="#188667", ms=4)
    axes[3].axhline(0, color="#999999", lw=0.8)
    axes[3].set_ylabel("Segmented area\nchange from frame 0 (%)")
    axes[3].set_xlabel("Recorded frame index (not wall-clock time)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output / "metrics.png", dpi=160)
    plt.close(fig)


def make_report(output, summary, rows, source):
    valid = [r for r in rows if r["shape_error"] is not None]
    top = sorted(valid, key=lambda r: r["shape_error"], reverse=True)[:5]
    area_text = lambda r: f"{r['area_change_pct']:+.2f}%" if r['area_change_pct'] is not None else "不可用"
    table = "".join(f"<tr><td>{r['frame']}</td><td>{r['shape_error']:.4f}</td><td>{r['angle_deg']:.2f}°</td><td>{area_text(r)}</td><td>{html.escape(r['review_flags'] or '未触发接触/质量提示')}</td></tr>" for r in top)
    sequence = [{"frame": r["frame"], "error": r["shape_error"], "flags": r["review_flags"], "elapsed": r["elapsed_seconds"]} for r in rows]
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CV Course Project · T 形状分析</title><style>
body{margin:0;background:#101825;color:#eaf1f9;font:17px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1100px;margin:auto;padding:36px 24px}h1{font-size:32px;margin-bottom:6px}h2{margin:32px 0 12px;font-size:23px}p{color:#c2cfdf}strong{color:#f0f6ff}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{background:#1a283b;border-radius:10px;padding:16px 24px;flex:1;min-width:140px}.card b{font-size:27px;display:block}.notice{border-left:4px solid #e5b15b;background:#252b35;padding:12px 20px}img,video{width:100%;border-radius:8px;background:#fff}input{width:100%;accent-color:#3bbfaa}table{width:100%;border-collapse:collapse;font-size:15px}td,th{padding:9px;border-bottom:1px solid #364052;text-align:left}a{color:#69d3cf}code{overflow-wrap:anywhere}.small{font-size:14px;color:#9fadc0}.legend{display:flex;gap:20px}.green{color:#32e696}.yellow{color:#ffd23c}button{background:#2ba28f;border:0;border-radius:6px;color:white;padding:8px 16px;cursor:pointer}
</style><main><p>CV COURSE PROJECT / FIRST VISUAL BASELINE</p><h1>画面里的 T，形状有没有保持稳定？</h1>
<p>从录制中提取粉色 T，只允许标准模板平移和旋转，再计算对齐后的轮廓误差。</p>
<div class="cards"><div class="card">分析图像<b>FRAME_COUNT 帧</b></div><div class="card">平均轮廓误差<b>MEAN_ERROR</b></div><div class="card">触发复核提示<b>REVIEW_COUNT 帧</b></div></div>
<p class="notice"><strong>这是可视化测量基线，还不是经过验证的异常检测器。</strong>分数是 1−IoU，越低表示分割轮廓与模板越接近；它不是异常概率。像素分辨率、颜色分割和遮挡也会产生误差。目前没有人工形变标签或校准好的正常/异常阈值。</p>
<h2>逐帧看：原始画面与拟合结果</h2><p class="legend"><span class="green">绿色：从图像分割的 T</span><span class="yellow">黄色：固定尺寸模板</span></p>
<p>编号 1–8 是<strong>拟合模板的八个角点</strong>，并非八个独立检测出的图像关键点。</p>
<img id="frameImage" src="frames/frame_0000.png" alt="原图与轮廓叠加"><input id="slider" type="range" min="0" max="MAX_FRAME" value="0" step="1" aria-label="选择录制帧"><button id="playButton" type="button">播放逐帧预览</button><p id="frameLabel"></p>
<h2>形状、转动和面积分开看</h2><img src="metrics.png" alt="轮廓误差、边界距离、转角及面积变化曲线"><p>“超过 1 像素的残差”忽略一个像素以内的差异，帮助检查边缘栅格化的影响；它同时也会忽略这个范围内的真实细微变化，不能代替原始误差。边界距离 p95 表示两条轮廓大部分位置的偏差量级。</p><p>面积曲线相对本段首帧；CSV 另存相对固定模板的面积差，供跨片段比较。横轴是保存的帧编号，不是实际操作时间；时间戳保存在 CSV 与原始 HDF5 中。</p>
<h2>误差较高的帧，优先人工复核</h2><p>排序仅按原始轮廓误差，不代表这些帧已被判定为形变。<code>gripper_nearby</code> 表示夹爪靠近，<code>possible_occlusion</code> 表示橙色夹爪可能覆盖模板；这些提示也不能排除未检测到的遮挡。</p>
<table><thead><tr><th>帧</th><th>1−IoU</th><th>绝对角度</th><th>面积变化</th><th>复核提示</th></tr></thead><tbody>TOP_ROWS</tbody></table>
<h2>导出</h2><p><a href="annotated_10fps.mp4" download>下载带轮廓的视频 MP4</a>（可用本地播放器打开）</p><p class="small">页面逐帧预览与 MP4 均以固定 10 FPS 播放，不代表真实操作速度。</p>
<p><a href="metrics.csv">逐帧指标 CSV</a> · <a href="summary.json">本次分析配置</a> · <a href="template.json">固定模板参数</a> · <a href="analysis.hdf5">分割、模板和角点数据</a></p>
<h2>这版结果应该怎样使用？</h2><p>先检查绿色轮廓是否真的沿着 T，再检查黄色模板能否跟随它转动。只有分割与遮挡问题排除后，轮廓误差才适合用于讨论形变。当前模板是参考画面的视觉近似，不能证明该参考本身完全无形变。比较多段录制时，应复用同一份模板；不要为每个疑似变形帧重新调整模板尺寸。</p>
<p>下一步：检查接触遮挡导致的位姿缺失，再检查运动评分的负样本设置。当前没有人工标注。</p>
<p class="small">来源：<code>SOURCE_PATH</code><br>模板来源：TEMPLATE_SOURCE<br>颜色阈值固定为本次粉色 T 场景；尚未验证其他颜色、相机或光照条件。</p>
</main><script>const frames=FRAME_JSON;const slider=document.getElementById('slider');const playButton=document.getElementById('playButton');let timer=null;function show(){const f=frames[Number(slider.value)];document.getElementById('frameImage').src='frames/frame_'+String(f.frame).padStart(4,'0')+'.png';document.getElementById('frameLabel').textContent='帧 '+f.frame+' / '+(frames.length-1)+'　录制后 '+f.elapsed.toFixed(3)+' 秒　误差 '+(f.error===null?'不可用':f.error.toFixed(4))+'　'+(f.flags||'未触发接触/质量提示');}slider.addEventListener('input',show);playButton.addEventListener('click',()=>{if(timer!==null){clearInterval(timer);timer=null;playButton.textContent='播放逐帧预览';}else{playButton.textContent='暂停';timer=setInterval(()=>{slider.value=(Number(slider.value)+1)%frames.length;show();},100);}});show();</script></html>"""
    replacements = {"FRAME_COUNT": str(len(rows)), "MEAN_ERROR": f"{summary['mean_shape_error']:.4f}" if valid else "不可用", "REVIEW_COUNT": str(summary["review_frame_count"]), "MAX_FRAME": str(len(rows) - 1), "TOP_ROWS": table, "SOURCE_PATH": html.escape(str(source)), "TEMPLATE_SOURCE": html.escape(str(summary["template_source"])), "FRAME_JSON": json.dumps(sequence, ensure_ascii=False).replace("<", "\\u003c")}
    for old, new in replacements.items():
        body = body.replace(old, new)
    (output / "report.html").write_text(body, encoding="utf-8")


def analyze(source: Path, output: Path, reference_frame=0, template_path=None):
    source = source.resolve()
    with h5py.File(source, "r") as data:
        if not data.attrs.get("complete", False):
            raise ValueError("The recording is still open/incomplete; stop and save it first.")
        frames = data["observations/images"][:]
        timestamps = data["observations/timestamp_unix"][:]
        if len(frames) != len(data["actions"]) + 1:
            raise ValueError("Recording images/actions are not aligned.")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not len(frames):
        raise ValueError("Expected a sequence of RGB uint8 observations")
    if timestamps.shape != (len(frames),) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError("Invalid or decreasing image timestamps")
    segments = [segment_t(frame) for frame in frames]
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if template_path:
        specification = json.loads(Path(template_path).read_text(encoding="utf-8"))
        if specification["image_shape"] != list(frames.shape[1:3]):
            raise ValueError("Shared template resolution differs from this recording")
        template = TTemplate(**specification["dimensions"])
        previous = None
        template_source = str(Path(template_path).resolve())
    else:
        if not 0 <= reference_frame < len(frames) or not segments[reference_frame]["valid"]:
            raise ValueError("Select a visible, unobstructed T reference frame")
        template, reference_pose = calibrate_template(segments[reference_frame]["mask"])
        previous = reference_pose
        template_source = f"{source.name}, frame {reference_frame} (visual calibration, not ground truth)"
        specification = {"dimensions": asdict(template), "image_shape": list(frames.shape[1:3]), "reference_recording": str(source), "reference_sha256": source_hash, "reference_frame": reference_frame, "reference_iou": float(reference_pose["iou"]), "angle_convention": "clockwise degrees in image coordinates; zero has top bar above stem"}
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    (output / "template.json").write_text(json.dumps(specification, indent=2), encoding="utf-8")
    rows, template_masks, corners, rendered_paths = [], [], [], []
    baseline_area = segments[0]["area"] if segments[0]["valid"] else None
    writer = None
    try:
        for index, (frame, segmentation) in enumerate(zip(frames, segments)):
            mask = segmentation["mask"]
            fitted = fit_pose(mask, template, previous) if segmentation["valid"] else None
            flags = list(segmentation["flags"])
            contact = {"orange_overlap_pixels": 0, "gripper_nearby": False, "possible_occlusion": False}
            if fitted:
                previous = fitted
                contact = contact_flags(frame, fitted["mask"])
                flags += [name for name in ("gripper_nearby", "possible_occlusion") if contact[name]]
                template_masks.append(fitted["mask"])
                corners.append(fitted["vertices"])
            else:
                template_masks.append(np.zeros(frame.shape[:2], dtype=bool))
                corners.append(np.full((8, 2), np.nan))
            measurements = measure_shape(mask, template_masks[-1], normalization_length_px=max(template.width, template.height), reference_area_px=baseline_area, possible_occlusion=contact["possible_occlusion"], segmentation_flags=flags)
            flags = measurements.pop("review_flags")
            measurements.pop("shape_error")
            measurements.pop("iou")
            if fitted is None:
                # An empty placeholder is not an estimated T. A missing fit has
                # no interpretable shape residual, even if a few pink pixels exist.
                measurements["tolerant_shape_error"] = None
                measurements["excess_beyond_tolerance_px"] = None
                measurements["missing_beyond_tolerance_px"] = None
            nearby_fragments, roi_error = 0, None
            if fitted:
                region = cv2.dilate(fitted["mask"].astype(np.uint8), np.ones((9, 9), dtype=np.uint8)).astype(bool)
                nearby_fragments = int((segmentation["candidate_mask"] & ~mask & region).sum())
                roi_mask = mask | (segmentation["candidate_mask"] & region)
                roi_error = 1 - float((roi_mask & fitted["mask"]).sum() / max(1, (roi_mask | fitted["mask"]).sum()))
                if nearby_fragments >= max(3, .01 * fitted["mask"].sum()):
                    flags.append("nearby_pink_fragments")
            row = {"frame": index, "timestamp_unix": float(timestamps[index]), "elapsed_seconds": float(timestamps[index] - timestamps[0]), "segmented_area_px": segmentation["area"], "area_change_pct": 100 * (segmentation["area"] / baseline_area - 1) if baseline_area is not None else None, "area_vs_continuous_fixed_template_pct": 100 * (segmentation["area"] / template.area - 1), "candidate_area_px": segmentation["candidate_area_px"], "discarded_pink_area_px": segmentation["discarded_area_px"], "pink_component_count": segmentation["component_count"], "nearby_fragment_pixels": nearby_fragments, "roi_shape_error_including_fragments": roi_error, "component_fraction": segmentation["component_fraction"], "cx_px": float(fitted["cx"]) if fitted else None, "cy_px": float(fitted["cy"]) if fitted else None, "angle_deg": float(fitted["angle_deg"]) if fitted else None, "template_iou": float(fitted["iou"]) if fitted else None, "shape_error": 1.0 - float(fitted["iou"]) if fitted else None, **measurements, **contact, "review_flags": ";".join(dict.fromkeys(flags))}
            rows.append(row)
            rendered = annotated_frame(frame, mask, fitted, row)
            target = output / "frames" / f"frame_{index:04d}.png"
            save_rgb(target, rendered)
            rendered_paths.append(target)
            if writer is None:
                writer = cv2.VideoWriter(str(output / "annotated_10fps.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (rendered.shape[1], rendered.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError("MP4 preview writer could not be opened")
            writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
            print(f"Frame {index + 1}/{len(frames)}: residual={row['shape_error']}, review={row['review_flags'] or 'none'}", flush=True)
    finally:
        if writer is not None:
            writer.release()
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    with h5py.File(output / "analysis.hdf5", "x") as data:
        data.attrs["source"] = str(source)
        data.attrs["source_sha256"] = source_hash
        data.attrs["method"] = "HSV segmentation + fixed-size rigid T fit; descriptive residual, not anomaly probability"
        data.create_dataset("segmentation_masks", data=np.asarray([s["mask"] for s in segments], dtype=np.uint8), compression="gzip")
        data.create_dataset("template_masks", data=np.asarray(template_masks, dtype=np.uint8), compression="gzip")
        data.create_dataset("fitted_template_corners_xy", data=np.asarray(corners, dtype=np.float32))
        data.create_dataset("timestamp_unix", data=timestamps)
    valid = [row for row in rows if row["shape_error"] is not None]
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "source": str(source), "source_sha256": source_hash, "frame_count": len(rows), "valid_fit_count": len(valid), "review_frame_count": sum(bool(r["review_flags"]) for r in rows), "mean_shape_error": float(np.mean([r["shape_error"] for r in valid])) if valid else None, "max_shape_error": max((r["shape_error"] for r in valid), default=None), "max_error_frame": max(valid, key=lambda r: r["shape_error"])["frame"] if valid else None, "template_source": template_source, "template_dimensions": asdict(template), "segmentation": config_dict(), "score": "1 - mask IoU after translation/rotation; fixed template dimensions", "anomaly_threshold": None, "limitations": ["No human deformation labels or calibrated anomaly threshold", "First-reference template is a visual baseline, not geometric ground truth", "Color segmentation limited to pink T; no completed occlusion correction", "Fitted template corners are not independent detected keypoints", "128px resolution introduces rasterization and boundary uncertainty"], "preview_fps": 10}
    summary.update({"analysis_version": 2, "tolerance_px": 1.0, "normalization_length_px": max(template.width, template.height), "mean_tolerant_shape_error": float(np.mean([r["tolerant_shape_error"] for r in valid])) if valid else None, "max_boundary_p95_px": max((r["boundary_p95_px"] for r in valid), default=None), "fragment_review_frames": [r["frame"] for r in rows if "nearby_pink_fragments" in r["review_flags"]], "area_change_reference": "area_change_pct is within-recording; area_vs_continuous_fixed_template_pct uses fixed cross-recording dimensions", "source_code_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in ("analyze.py", "geometry.py", "segmentation.py", "metrics_v2.py")}})
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_chart(rows, output)
    make_report(output, summary, rows, source)
    return output / "report.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path, help="trajectory.hdf5 or its containing directory; default: latest recording")
    parser.add_argument("--output", type=Path, help="new output directory (must not exist)")
    parser.add_argument("--reference-frame", type=int, default=0)
    parser.add_argument("--template", type=Path, help="reuse fixed dimensions from a previous template.json")
    parser.add_argument("--open", action="store_true", help="open the completed local HTML report")
    args = parser.parse_args()
    source = args.recording
    if source is None:
        candidates = list((ROOT / "recordings").glob("*/trajectory.hdf5"))
        if not candidates:
            parser.error("No recording found. Record and save a trajectory first.")
        source = max(candidates, key=lambda path: path.stat().st_mtime)
    if source.is_dir():
        source = source / "trajectory.hdf5"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:4]
    output = args.output or ROOT / "analyses" / f"{source.parent.name}_{stamp}"
    report = analyze(source, output.resolve(), args.reference_frame, args.template)
    print("Report:", report, flush=True)
    if args.open:
        os.startfile(str(report))


if __name__ == "__main__":
    main()
