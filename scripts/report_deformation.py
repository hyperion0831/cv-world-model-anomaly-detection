"""Render complete SAM/MPPI collection runs and export rule-selected windows. CPU only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
MODES = ("guided", "random", "hold")
LABELS = {"guided": "SAM 引导 MPPI", "random": "随机动作", "hold": "固定动作，模型继续预测"}
COLORS = {"guided": "#31c6a8", "random": "#efae56", "hold": "#9faaf0"}
REASONS = {"invalid_confidence": "置信度无效", "low_confidence": "置信度低", "empty_mask": "未分割出目标",
           "too_few_pixels": "目标像素过少", "area_ratio_out_of_range": "面积变化过大", "fragmented_mask": "分割碎裂",
           "observed_touches_boundary": "目标到达画面边界", "selected_cross_tile": "分割跨格",
           "possible_undersegmentation": "可能漏分", "fitted_touches_or_crosses_boundary": "拟合轮廓越界",
           "possible_occlusion": "可能被遮挡", "execution_feedback_incomplete": "反馈未完成"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fmt(value, digits=3):
    return "—" if value is None or not math.isfinite(float(value)) else f"{float(value):.{digits}f}"


def load_runs(root):
    if read(root / "status.json").get("status") != "complete":
        raise ValueError("Collection root is incomplete")
    config, top_summary = read(root / "config.json"), read(root / "summary.json")
    summaries = {(s["mode"], int(s["seed"])): s for s in top_summary}
    expected = {(m, int(s)) for s in config["seeds"] for m in config["modes"]}
    if set(summaries) != expected or len(top_summary) != len(expected):
        raise ValueError("Top-level summary does not match configured runs")
    runs = []
    for seed in config["seeds"]:
        for mode in config["modes"]:
            directory = root / f"{mode}_s{seed}"
            summary, rows = read(directory / "summary.json"), read(directory / "frame_scores.json")
            if not summary["complete"] or read(directory / "status.json")["status"] != "complete":
                raise ValueError(f"Incomplete run: {directory}")
            if summary != summaries[(mode, int(seed))]:
                raise ValueError(f"Per-run and top-level summaries differ: {directory}")
            with h5py.File(directory / "trajectory.hdf5", "r") as f:
                if not bool(f.attrs["complete"]):
                    raise ValueError(f"Incomplete HDF5: {directory}")
                frames, masks = f["observations/images"][:], f["sam/masks"][:]
                actions, normalized = f["actions"][:], f["normalized_actions"][:]
                context, indices = f["source/context_rgb"][:], f["source/context_frame_indices"][:]
                source_path = str(f.attrs["source_hdf5"])
                if f.attrs["action_alignment"] != "images[i] -- actions[i] --> images[i+1]":
                    raise ValueError("Unexpected action alignment")
            n = len(frames)
            if (frames.dtype != np.uint8 or frames.shape[1:] != (128, 128, 3)
                or masks.shape != frames.shape[:3] or len(rows) != n
                or actions.shape != (n - 1, 4) or normalized.shape != (n - 1, 4)
                or not np.isfinite(actions).all() or not np.isfinite(normalized).all()
                or n != config["steps"] + 1 or summary["n_frames"] != n or summary["n_actions"] != n - 1
                or [r["step"] for r in rows] != list(range(n))):
                raise ValueError(f"Invalid frame/action/score counts: {directory}")
            if context.shape != (10, 128, 128, 3) or not np.array_equal(indices, np.arange(config["source_end_frame"]-9, config["source_end_frame"]+1)):
                raise ValueError("Source context indices do not match the configuration")
            for row in rows:
                if row["valid"] and (row.get("gain") is None or row.get("residual") is None):
                    raise ValueError("Valid row has missing measurement")
            candidates = [r["step"] for r in rows if r.get("negative_candidate", False)]
            valid = sum(bool(r["valid"]) for r in rows)
            gain = max((r["gain"] for r in rows if r["valid"]), default=None)
            if candidates != summary["candidate_frames"] or valid != summary["valid_frames"] or gain != summary["max_gain"]:
                raise ValueError(f"Recomputed statistics differ: {directory}")
            evaluated = sum(len(read(p)["metrics"]) for p in sorted((directory / "candidates").glob("*.json")))
            runs.append(dict(mode=mode, seed=int(seed), path=directory, frames=frames, masks=masks, rows=rows,
                             context=context, source_path=source_path, source_indices=indices.tolist(), summary=summary,
                             stats=dict(mode=mode, seed=int(seed), n_frames=n, n_actions=n-1, valid_frames=valid,
                                        candidate_frames=len(candidates), evaluated_candidates=evaluated,
                                        max_gain=gain, wall_s=summary["wall_s"])))
    return config, runs


def find_fonts():
    candidates = [Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    source = next((p for p in candidates if p.is_file()), None)
    return {n: ImageFont.truetype(str(source), n) if source else ImageFont.load_default() for n in (16, 18, 22, 24)}, str(source)


def find_ffmpeg(requested):
    choices = [requested, shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        choices.append(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass
    return next((str(p) for p in choices if p and Path(p).is_file()), None)


def wrap(draw, text, x, y, font, max_width=384, line_height=23):
    line = ""
    for char in text:
        if draw.textlength(line + char, font=font) > max_width and line:
            draw.text((x, y), line, font=font, fill="#bac7d8")
            y += line_height
            line = ""
        line += char
    draw.text((x, y), line, font=font, fill="#bac7d8")


def render_frame(seed, step, by_mode, fonts):
    canvas = Image.new("RGB", (1248, 870), "#101b2a")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), f"seed {seed} · step {step} | 上：生成原图；下：SAM 轮廓", font=fonts[24], fill="white")
    for col, mode in enumerate(MODES):
        x = col * 416 + 16
        draw.text((x, 53), LABELS[mode], font=fonts[22], fill=COLORS[mode])
        if mode not in by_mode:
            draw.text((x, 200), "本次未运行", font=fonts[24], fill="white")
            continue
        run, row = by_mode[mode], by_mode[mode]["rows"][step]
        rgb = run["frames"][step]
        canvas.paste(Image.fromarray(rgb).resize((384, 384), Image.Resampling.NEAREST), (x, 92))
        draw.text((x, 490), f"形状残差 {fmt(row['residual'])}", font=fonts[22], fill="white")
        draw.text((x, 520), f"比初始重建增加 {fmt(row['gain'])}", font=fonts[22], fill="white")
        label = "不计入形变候选" if not row["valid"] else ("规则筛出的候选" if row.get("negative_candidate") else "有效评分")
        draw.text((x, 552), label, font=fonts[22], fill="#f6b66b" if not row["valid"] or row.get("negative_candidate") else "#8cd5c5")
        if row["reasons"]:
            wrap(draw, "、".join(REASONS.get(r, r) for r in row["reasons"]), x, 585, fonts[16])
        draw.text((x, 645), "绿色：SAM 分割边界", font=fonts[18], fill="#bac7d8")
        overlay = rgb.copy()
        contours, _ = cv2.findContours(run["masks"][step].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (55, 235, 156), 1)
        canvas.paste(Image.fromarray(overlay).resize((192, 192), Image.Resampling.NEAREST), (x, 673))
    return np.asarray(canvas)


def video(seed, by_mode, fonts, out, fps, ffmpeg):
    count = len(next(iter(by_mode.values()))["frames"])
    if any(len(r["frames"]) != count for r in by_mode.values()):
        raise ValueError("Comparison timelines differ in length")
    destination = out / f"seed{seed}_comparison.mp4"
    intermediate = out / f"seed{seed}_source.mp4" if ffmpeg else destination
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1248, 870))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {intermediate}")
    try:
        for step in range(count):
            picture = render_frame(seed, step, by_mode, fonts)
            if step == 0:
                Image.fromarray(picture).save(out / f"seed{seed}_preview.png")
            writer.write(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    encoding = "mp4v"
    if ffmpeg:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(intermediate), "-c:v", "libx264",
                   "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
        result = subprocess.run(command, capture_output=True, text=True)
        save(out / f"seed{seed}_encode.json", dict(command=command, exit_status=result.returncode, stderr=result.stderr))
        if result.returncode:
            raise RuntimeError(f"ffmpeg failed: {result.stderr}")
        encoding = "h264"
    cap = cv2.VideoCapture(str(destination))
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[:2] != (870, 1248):
            raise ValueError("Decoded video size changed")
        decoded += 1
    cap.release()
    if decoded != count:
        raise ValueError("Video lost frames")
    return dict(seed=seed, file=destination.name, frames=count, fps=fps, duration_s=count/fps,
                codec=encoding, sha256=sha(destination))


def chart(seed, by_mode, threshold):
    max_step = max(len(r["rows"])-1 for r in by_mode.values())
    ceiling = max([threshold, 0.1] + [float(row["gain"]) for r in by_mode.values() for row in r["rows"] if row["valid"]]) * 1.12
    x = lambda step: 55 + 725 * step / max(1, max_step)
    y = lambda gain: 220 - 180 * gain / ceiling
    parts = ['<svg viewBox="0 0 820 280" role="img" aria-label="有效帧相对初始重建的残差增加">',
             '<rect width="820" height="280" fill="#162536"/>',
             '<path d="M55 35 V220 H780" stroke="#8190a4" fill="none"/>',
             f'<path d="M55 {y(threshold):.1f} H780" stroke="#aaa" stroke-dasharray="5 5"/>',
             f'<text x="60" y="{y(threshold)-5:.1f}" fill="#bbc7d9" font-size="12">候选阈值 {threshold:g}</text>',
             '<text x="56" y="242" fill="#bbc7d9" font-size="13">step 0</text>',
             f'<text x="730" y="242" fill="#bbc7d9" font-size="13">{max_step}</text>',
             f'<text x="4" y="44" fill="#bbc7d9" font-size="12">{ceiling:.2f}</text>',
             '<text x="30" y="222" fill="#bbc7d9" font-size="12">0</text>']
    for mode in MODES:
        if mode not in by_mode:
            continue
        path, previous_valid = [], False
        for row in by_mode[mode]["rows"]:
            if row["valid"]:
                path.append(f'{"L" if previous_valid else "M"}{x(row["step"]):.1f},{y(row["gain"]):.1f}')
                parts.append(f'<circle cx="{x(row["step"]):.1f}" cy="{y(row["gain"]):.1f}" r="2.3" fill="{COLORS[mode]}"/>')
            previous_valid = row["valid"]
        parts.append(f'<path d="{" ".join(path)}" stroke="{COLORS[mode]}" stroke-width="2" fill="none"/>')
    parts.append('</svg>')
    return "".join(parts)


def samples(runs, config):
    windows = []
    for run in runs:
        for end in range(4, len(run["rows"])):
            rows = run["rows"][end-4:end+1]
            if not (all(r["valid"] for r in rows) and rows[-1].get("negative_candidate", False)
                    and sum(bool(r.get("negative_candidate", False)) for r in rows[-3:]) >= 2):
                continue
            windows.append(dict(id=f'{run["mode"]}_s{run["seed"]}_{end-4:04d}_{end:04d}',
                                mode=run["mode"], seed=run["seed"], kind="rule_generated_candidate", visual_review="pending",
                                trajectory=str((run["path"] / "trajectory.hdf5").resolve()),
                                image_dataset="observations/images", frame_indices=list(range(end-4, end+1)),
                                action_indices=list(range(end-4, end)), frame_scores=str((run["path"] / "frame_scores.json").resolve()),
                                source_hdf5=run["source_path"], source_context_frame_indices=run["source_indices"],
                                residuals=[r["residual"] for r in rows], gains=[r["gain"] for r in rows]))
    return dict(schema="deformation-candidate-windows-v1", window_observations=5, window_transitions=4,
                candidate_gain_threshold=config["candidate_gain_threshold"],
                rule="all five valid; final frame negative_candidate; at least two of final three negative_candidate",
                visual_review="pending", windows=windows, count=len(windows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--fps", type=float, default=10)
    args = parser.parse_args()
    if args.fps <= 0 or not math.isfinite(args.fps):
        raise ValueError("fps must be positive")
    root, out = args.run.resolve(), args.out.resolve()
    config, runs = load_runs(root)
    out.mkdir(parents=True, exist_ok=False)
    fonts, font_path = find_fonts()
    ffmpeg = find_ffmpeg(args.ffmpeg)
    manifest = samples(runs, config)
    save(out / "samples_manifest.json", manifest)
    Image.fromarray(runs[0]["context"][-1]).resize((384, 384), Image.Resampling.NEAREST).save(out / "source_reference.png")
    Image.fromarray(runs[0]["frames"][0]).resize((384, 384), Image.Resampling.NEAREST).save(out / "initial_reconstruction.png")
    videos, chart_html = [], []
    for seed in config["seeds"]:
        by_mode = {r["mode"]: r for r in runs if r["seed"] == seed}
        info = video(seed, by_mode, fonts, out, args.fps, ffmpeg)
        videos.append(info)
        chart_html.append(f'<h2>seed {seed}：完整 {info["frames"]} 帧</h2><video controls preload="metadata" poster="seed{seed}_preview.png" src="{info["file"]}"></video>'
                          + chart(seed, by_mode, config["candidate_gain_threshold"]))
    stats = [r["stats"] for r in runs]
    save(out / "summary_statistics.json", dict(run=str(root), rows=stats, videos=videos, candidate_windows=manifest["count"],
                                              created_utc=datetime.now(timezone.utc).isoformat(), font=font_path))
    header = "| seed | 方法 | 有效帧 / 总帧 | 候选帧 | 评估候选数 | 最大残差增加 | 采集秒数 |\n|---|---|---:|---:|---:|---:|---:|"
    table = [header] + [f'| {s["seed"]} | {LABELS[s["mode"]]} | {s["valid_frames"]}/{s["n_frames"]} | {s["candidate_frames"]} | {s["evaluated_candidates"]} | {fmt(s["max_gain"])} | {fmt(s["wall_s"],1)} |' for s in stats]
    initial = read(root / "initial_metrics.json")["baseline_residual"]
    intro = (f'我们从真实录像的第 {config["source_end_frame"]-9}–{config["source_end_frame"]} 帧初始化世界模型，'
             f'每条轨迹生成 {config["steps"]} 步。SAM 引导 MPPI 搜索更大的形状残差，随机动作与固定动作作为对照；各方法使用相同的执行噪声种子。')
    reward = (f'形状残差是 SAM mask 与初始真实轮廓经过平移、旋转对齐后的 1−IoU；轮廓尺寸固定。'
              f'首张生成重建图的残差为 {initial:.4f}，reward 使用超过该值的增加量。'
              f'有效帧增加至少 {config["candidate_gain_threshold"]:g} 时标为候选；分割缺失、可能漏分或遮挡等帧保留在视频中，不计入形变候选。')
    windows = f'按五帧均有效、末帧为候选且末三帧至少两帧为候选的规则，共筛出 {manifest["count"]} 个窗口；索引保存在 samples_manifest.json，待看原图确认。'
    interpretation = '表中的候选数反映规则筛选结果。是否发生可见形变、是否有推动接触，要结合连续原图判断。视频保留所有执行帧，step 0 是世界模型重建图；真实参考图单独放在下面。'
    md = '\n\n'.join(['# SAM 反馈与 MPPI 形变采集', intro, reward, '\n'.join(table), windows, interpretation,
                        '绿色 / 橙色 / 紫色曲线分别对应 SAM 引导、随机动作和固定动作；无效帧断开，不补分数。',
                        '\n'.join(f'- [seed {v["seed"]} 完整对比视频]({v["file"]})' for v in videos),
                        f'运行目录：`{root}`。原始 RGB、动作、分割及逐帧分数保存在各方法目录；完整候选预测保存在 guided 目录和 sam 请求归档。'])
    (out / "RESULTS.md").write_text(md + '\n', encoding="utf-8")
    table_html = '<table><tr><th>seed</th><th>方法</th><th>有效帧 / 总帧</th><th>候选帧</th><th>评估候选数</th><th>最大残差增加</th><th>采集秒数</th></tr>'
    for s in stats:
        table_html += f'<tr><td>{s["seed"]}</td><td>{LABELS[s["mode"]]}</td><td>{s["valid_frames"]}/{s["n_frames"]}</td><td>{s["candidate_frames"]}</td><td>{s["evaluated_candidates"]}</td><td>{fmt(s["max_gain"])}</td><td>{fmt(s["wall_s"],1)}</td></tr>'
    table_html += '</table>'
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>SAM 反馈与 MPPI 形变采集</title><style>body{background:#101b2a;color:#e9eff5;font:17px/1.7 "Microsoft YaHei",sans-serif;max-width:1250px;margin:30px auto;padding:0 20px}h1{font-size:30px}h2{font-size:23px;margin-top:35px}video,svg{width:100%;background:#162536}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #3b495a;text-align:left}a{color:#58d9bc}.refs{display:flex;gap:25px}.refs img{max-width:100%;width:384px}code{overflow-wrap:anywhere}</style><h1>SAM 反馈与 MPPI 形变采集</h1>'
    page += ''.join('<p>' + html.escape(s) + '</p>' for s in (intro, reward)) + table_html
    page += '<p>' + html.escape(windows) + '</p><p>' + html.escape(interpretation) + '</p>'
    page += '<p><span style="color:#31c6a8">SAM 引导</span> · <span style="color:#efae56">随机动作</span> · <span style="color:#9faaf0">固定动作</span>；曲线只连接相邻有效帧。</p>' + ''.join(chart_html)
    page += '<h2>真实参考与初始重建</h2><div class="refs"><figure><img src="source_reference.png"><figcaption>真实上下文最后一帧</figcaption></figure><figure><img src="initial_reconstruction.png"><figcaption>step 0：世界模型重建</figcaption></figure></div>'
    page += '<p><a href="RESULTS.md">文字结果</a> · <a href="summary_statistics.json">实际汇总数据</a> · <a href="samples_manifest.json">候选窗口索引</a></p><p>运行目录：<code>' + html.escape(str(root)) + '</code></p></html>'
    (out / "report.html").write_text(page, encoding="utf-8")
    print(json.dumps(dict(report=str(out / "report.html"), videos=videos, candidate_windows=manifest["count"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
