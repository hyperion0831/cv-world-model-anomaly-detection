"""Render an existing generated sequence with its frozen per-frame shape penalty."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CLIP = 'ep0_s43_bilateral_inward_then_hold'
SOURCE = ROOT / f'experiments/stress_rollouts/runs/{CLIP}/capture/20260922T063933_994d7c/trajectory.hdf5'
ANALYSIS = ROOT / f'analyses/stress_batch_v2_20260922/{CLIP}'
SCORES = ROOT / f'experiments/temporal_scorer/runs/20260927_v1/assessment/applications/stress_batch_v2_20260922__{CLIP}/frame_scores.csv'
FFMPEG = ROOT / '.cache/progress_showcase_deps/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
PUBLIC_NAME = '06_形状扣分示例.mp4'
LAST_FRAME = 170
FPS = 10
SIZE = (1600, 980)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def render_video(target: Path, validation: Path):
    import cv2
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    target, validation = target.resolve(), validation.resolve()
    if target.exists() or validation.exists():
        raise FileExistsError('Preserve existing videos and receipts; choose new output paths')
    target.parent.mkdir(parents=True, exist_ok=True)
    validation.parent.mkdir(parents=True, exist_ok=True)
    previews = validation.parent / (validation.stem + '_frames')
    previews.mkdir(exist_ok=False)
    source_hash = sha(SOURCE)
    summary = json.loads((ANALYSIS / 'summary.json').read_text(encoding='utf-8'))
    assert summary['source_sha256'] == source_hash
    scores, metrics = read_rows(SCORES), read_rows(ANALYSIS / 'metrics.csv')
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (SOURCE, SCORES, ANALYSIS / 'metrics.csv')}
    font_path, bold_path = 'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/msyhbd.ttc'
    fonts = {(size, bold): ImageFont.truetype(bold_path if bold else font_path, size)
             for size in (20, 22, 23, 24, 28, 36, 50, 56) for bold in (False, True)}
    command = [str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{SIZE[0]}x{SIZE[1]}',
               '-r', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2',
               '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
    selected = {0, 29, 30, 40, 80, 96, 152, LAST_FRAME}
    red, green, white, muted = '#ff8589', '#6be0c5', '#eef5fa', '#b7c7da'
    frame_records = []
    stderr_path = validation.with_suffix('.ffmpeg.stderr.log')
    with stderr_path.open('w', encoding='utf-8') as stderr, h5py.File(SOURCE, 'r') as data:
        frames = data['observations/images']
        assert len(frames) == len(scores) == len(metrics) == 401
        reference = Image.fromarray(frames[0]).resize((512, 512), Image.Resampling.NEAREST)
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            for i in range(LAST_FRAME + 1):
                row, metric = scores[i], metrics[i]
                assert int(row['frame']) == int(metric['frame']) == i
                residual = float(row['shape_residual'])
                assert abs(residual - float(metric['shape_error'])) < 1e-12
                penalty = int(row['shape_penalty'])
                assert penalty == int(residual > 0.1)
                current = Image.fromarray(frames[i]).resize((512, 512), Image.Resampling.NEAREST)
                with Image.open(ANALYSIS / f'frames/frame_{i:04d}.png') as stored:
                    stored = stored.convert('RGB')
                    assert np.array_equal(np.asarray(stored.crop((16, 56, 528, 568))), np.asarray(current))
                    overlay = stored.crop((544, 56, 1056, 568))
                canvas = Image.new('RGB', SIZE, '#101b2a')
                draw = ImageDraw.Draw(canvas)

                def text(x, y, value, size=22, bold=False, color=white):
                    font = fonts[size, bold]
                    bounds = draw.textbbox((x, y), value, font=font)
                    assert bounds[2] <= SIZE[0] - 10 and bounds[3] < SIZE[1], (value, bounds)
                    draw.text((x, y), value, font=font, fill=color)

                text(24, 17, 'T 的形状变化与扣分', 36, True)
                text(1230, 30, f'原始帧 {i} / {LAST_FRAME}', 24, color=muted)
                text(24, 74, '初始 T、当前画面和固定模板一起看', 23, color=muted)
                text(20, 108, '初始画面 · 第 0 帧', 22)
                text(548, 108, '当前模型生成画面', 22)
                text(1076, 108, '绿色：分割　黄色：固定模板', 22)
                canvas.paste(reference, (16, 146))
                canvas.paste(current, (544, 146))
                canvas.paste(overlay, (1072, 146))
                for box in ((16, 686, 528, 899), (544, 686, 1056, 899), (1072, 686, 1584, 899)):
                    draw.rounded_rectangle(box, radius=14, fill='#1c2d40')
                draw.rounded_rectangle((16, 686, 528, 899), radius=14, fill='#402632' if penalty else '#173c38')
                color = red if penalty else green
                text(40, 703, '这一帧的形状扣分', 23, color=muted)
                text(40, 741, '本帧扣 1 分' if penalty else '本帧不扣分', 56 if penalty else 50, True, color)
                text(40, 832, f'残差 {residual:.4f}  {">" if penalty else "≤"}  0.1', 28, color=color)

                text(566, 703, '形状残差（对齐后的 1 − IoU）', 23)
                x0, x1, y0, y1 = 590, 1000, 751, 861
                point = lambda n, value: (x0 + n / LAST_FRAME * (x1-x0), y1 - value / .65 * (y1-y0))
                draw.line((x0, y0, x0, y1, x1, y1), fill='#61738a', width=2)
                for value in (0., .3, .6):
                    y = point(0, value)[1]
                    text(555, y-13, f'{value:.1f}', 20, color=muted)
                threshold_y = point(0, .1)[1]
                for x in range(x0, x1, 12):
                    draw.line((x, threshold_y, min(x+6, x1), threshold_y), fill=red, width=2)
                text(1007, threshold_y-15, '0.1', 20, color=red)
                points = [point(j, float(scores[j]['shape_residual'])) for j in range(i+1)]
                for j in range(1, len(points)):
                    draw.line([points[j-1], points[j]], fill=red if scores[j]['shape_penalty']=='1' else green, width=3)
                x, y = points[-1]
                draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
                text(587, 866, '0', 20, color=muted)
                text(921, 866, '帧 170', 20, color=muted)

                text(1096, 703, '运动网络（GRU）', 23)
                if row['motion_status'] == 'available':
                    text(1096, 755, f'一致性分数 {float(row["motion_score"]):.3f}', 28)
                    text(1096, 814, '与左侧形状扣分分开计算', 22, color=muted)
                else:
                    text(1096, 755, '当前窗口未评分', 28, color=muted)
                    reason = '还不足连续五帧' if row['motion_status']=='need_five_observations' else '位姿未通过质量筛选'
                    text(1096, 814, reason, 23, color=muted)
                text(24, 918, '形状规则：残差 > 0.1，每帧扣 1 分，不累计。', 23)
                text(24, 952, '世界模型生成画面；遮挡和分割也会影响残差。连续原始帧 0–170，10 fps 回放。', 20, color=muted)
                encoder.stdin.write(canvas.tobytes())
                if i in selected:
                    canvas.save(previews / f'frame_{i:04d}.png')
                frame_records.append({'frame': i, 'shape_residual': residual, 'shape_penalty': penalty,
                                      'motion_status': row['motion_status']})
                if i % 50 == 0:
                    print(f'Encoded {i+1}/{LAST_FRAME+1}', flush=True)
            encoder.stdin.close()
            exit_code = encoder.wait()
            if exit_code:
                raise RuntimeError(f'Encoder failed with exit status {exit_code}')
        except BaseException:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            raise
    capture = cv2.VideoCapture(str(target))
    count = 0
    while True:
        okay, decoded = capture.read()
        if not okay:
            break
        assert decoded.shape[:2] == (SIZE[1], SIZE[0])
        if count in selected:
            Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)).save(previews / f'decoded_{count:04d}.png')
        count += 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert count == LAST_FRAME+1 and abs(fps-FPS) < 1e-8
    assert all(sha(ROOT / name) == fingerprint for name, fingerprint in inputs.items())
    report = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'video': str(target), 'sha256': sha(target), 'bytes': target.stat().st_size,
              'source_clip': CLIP, 'source_hashes': inputs, 'source_frame_range_inclusive': [0, LAST_FRAME],
              'frame_count': count, 'fps': fps, 'duration_seconds': count/FPS,
              'initial_penalty': frame_records[0]['shape_penalty'],
              'penalized_frames': sum(r['shape_penalty'] for r in frame_records),
              'displayed_scores': frame_records,
              'raw_panels_exact_before_encoding': True, 'overlay_from_existing_analysis': True,
              'encoder_command': command, 'encoder_exit_status': exit_code, 'encoder_stderr': str(stderr_path),
              'no_new_inference': True, 'gpu_used': False, 'visual_check_pending': True}
    validation.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('displayed_scores', 'encoder_command')}, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    args = parser.parse_args()
    render_video(args.output, args.validation)
