"""Package existing PushT results for a direction-alignment conversation.

No inference, new trajectories, or human labels are produced by this script.
Run with the host Python; publishing-only dependencies live outside the model venv.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from xml.sax.saxutils import escape
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/progress_showcase_deps"))
import imageio_ffmpeg
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

OUT = ROOT / "handoff/Progress_20260922"
PDF = ROOT / "output/pdf/Progress_20260922.pdf"
TMP = ROOT / ".cache/progress_showcase_20260922"
RAW = ROOT / "experiments/stress_rollouts/runs/ep0_s43_bilateral_inward_then_hold/capture/20260922T063933_994d7c/trajectory.hdf5"
ANALYSIS = ROOT / "analyses/stress_batch_v2_20260922/ep0_s43_bilateral_inward_then_hold"
ZIP = ROOT / "handoff/Progress_20260922.zip"
PUBLIC_FILES = ("Progress_20260922.pdf", "02_模型生成录像.mp4", "03_分割与模板分析.mp4")

MESSAGE = """我们已经完成操作录制、T 的分割、固定尺寸模板拟合和逐帧打分，也能看到一些明显的轮廓变化。材料包括一页说明和效果视频，用于梳理当前结果和后续工作。
"""

README = """CV Course Project

先看 Progress_20260922.pdf，再看两段效果视频即可。

- 02_模型生成录像.mp4：没有分析标记的模型生成画面。
- 03_分割与模板分析.mp4：同一段画面，左边原图，右边绿色分割和黄色固定尺寸模板。
- 进展说明草稿.txt：可以直接复制，也可以按自己的语气改写。

完整解压后可直接打开，不需要安装模型。先交流下一步方向，人工标注暂未开始。
evidence 文件夹仅供需要时核查来源，不必逐项阅读。
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_existing_frames():
    code = r'''
from pathlib import Path
import h5py
from PIL import Image
import sys
source, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
with h5py.File(source, 'r') as f:
    frames = f['observations/images']
    assert frames.shape == (401,128,128,3)
    for i, rgb in enumerate(frames):
        Image.fromarray(rgb).save(out / f'frame_{i:04d}.png')
print('Exported 401 existing RGB frames; no model inference.')
'''
    subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), "-c", code,
                    str(RAW), str(TMP / "raw_frames")], check=True, cwd=ROOT)


def encode(source: Path, target: Path, scale: str | None = None):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-framerate", "10", "-start_number", "0", "-i", str(source)]
    if scale:
        cmd += ["-vf", scale]
    cmd += ["-frames:v", "401", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(target)]
    subprocess.run(cmd, check=True)


W, H = 595.276, 841.89
M = 40
INK = colors.HexColor("#163047")
MUTED = colors.HexColor("#526577")
TEAL = colors.HexColor("#087F86")
LIGHT = colors.HexColor("#EFF6F7")
LINE = colors.HexColor("#D8E3E8")
BOUNDS = []


def make_pdf(rows):
    pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("YaHeiBold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    c = canvas.Canvas(str(PDF), pagesize=(W, H))
    c.setTitle("CV Course Project")
    c.setAuthor("CV Course Project")
    c.setSubject("T 形状分析与后续方向")

    def text(x, top, value, size=10, bold=False, color=INK):
        c.setFont("YaHeiBold" if bold else "YaHei", size)
        c.setFillColor(color)
        c.drawString(x, H - top - size, value)

    def para(value, x, top, width, size=10, leading=16, color=INK, bold=False, limit=None):
        style = ParagraphStyle("body", fontName="YaHeiBold" if bold else "YaHei", fontSize=size,
                               leading=leading, textColor=color, wordWrap="CJK", alignment=TA_LEFT)
        p = Paragraph(escape(value).replace("\n", "<br/>"), style)
        _, height = p.wrap(width, 1000)
        if limit is not None:
            assert height <= limit, (value, height, limit)
        p.drawOn(c, x, H - top - height)
        BOUNDS.append({"page": c.getPageNumber(), "top": top, "bottom": top + height, "text": value})
        return height

    def rule(top):
        c.setStrokeColor(LINE)
        c.line(M, H - top, W - M, H - top)

    def card(x, top, width, height, fill=LIGHT):
        c.setFillColor(fill)
        c.roundRect(x, H - top - height, width, height, 8, fill=1, stroke=0)

    width = W - 2*M
    text(M, 40, "CV Course Project", 26, bold=True)
    text(451, 49, "2026.09.22", 8, color=MUTED)
    text(M, 84, "T 形状分析", 14, color=TEAL, bold=True)
    rule(119)

    text(M, 144, "现在做到哪一步了", 13, bold=True)
    para("我们已经配好环境和录制功能，可以操作机械臂推 T 并保存过程。分析部分完成了分割、面积变化计算和固定大小的 T 模板匹配，可以查看每一帧的位置、角度和形状误差。", M, 172, width, 10.5, 18, limit=54)

    text(M, 238, "推的时候会这样", 13, bold=True)
    iw = (W - 2*M - 2*12)/3
    for j, (frame, caption) in enumerate([(0, "开始时的 T"), (96, "后来变窄了"), (152, "看起来像 L")]):
        x = M + j*(iw+12)
        c.drawImage(str(TMP / "raw_frames" / f"frame_{frame:04d}.png"), x, H-267-iw, iw, iw)
        text(x, 267+iw+11, caption, 10, bold=True, color=TEAL)
    para("这几张来自同一段视频，是用脚本操作模型录下来的。", M, 469, width, 9.5, 16, MUTED, limit=32)

    para("有些录像里，推着推着 T 就变窄了，对应的形状误差也变大了。但机械臂挡住它、画面变糊时，误差也可能变大，我们还没把这几种情况分清。", M, 506, width, 10.5, 18, limit=54)

    rule(578)
    text(M, 600, "后续需要做什么", 14, bold=True)
    para("后续需要确定工作重点，并检查如何区分轮廓变化、遮挡和分割误差。", M, 632, width, 11, 19, limit=38)

    rule(775)
    text(M, 789, "配套视频：模型生成画面 / 分割与模板分析", 8.5, color=MUTED)
    c.showPage()
    c.save()
    (TMP / "pdf_layout_bounds.json").write_text(json.dumps(BOUNDS, ensure_ascii=False, indent=2), encoding="utf-8")


def package_public_files():
    """Ship only the presentation and videos, never internal notes or chat drafts."""
    paths = [OUT / name for name in PUBLIC_FILES]
    assert all(p.is_file() for p in paths), "Missing public showcase artifact"
    assert {p.name for p in OUT.iterdir()} == set(PUBLIC_FILES), "Move private material out of the public folder before packaging"
    assert paths[0].read_bytes() == PDF.read_bytes(), "Public PDF is out of sync"
    manifest = {"public_files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths],
                "internal_material_included": False}
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "public_package_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    staged_zip = ZIP.with_suffix(".pending.zip")
    with zipfile.ZipFile(staged_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in paths:
            z.write(p, arcname=OUT.name + "/" + p.name)
    with zipfile.ZipFile(staged_zip) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {OUT.name + "/" + name for name in PUBLIC_FILES}
        for p in paths:
            assert z.read(OUT.name + "/" + p.name) == p.read_bytes()
    staged_zip.replace(ZIP)
    print(json.dumps({"folder": str(OUT), "zip": str(ZIP), "public_file_count": len(paths),
                      "zip_bytes": ZIP.stat().st_size}, ensure_ascii=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PDF.parent.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    internal = TMP / "internal_only"
    internal.mkdir(exist_ok=True)
    rows = list(csv.DictReader((ANALYSIS / "metrics.csv").open(encoding="utf-8-sig")))
    summary = json.loads((ANALYSIS / "summary.json").read_text(encoding="utf-8"))
    assert len(rows) == 401
    assert sha(RAW) == summary["source_sha256"]
    if not all((TMP / "raw_frames" / f"frame_{i:04d}.png").exists() for i in range(401)):
        extract_existing_frames()
    make_pdf(rows)
    shutil.copy2(PDF, OUT / PDF.name)
    if not (OUT / "02_模型生成录像.mp4").exists():
        encode(TMP / "raw_frames/frame_%04d.png", OUT / "02_模型生成录像.mp4", "scale=512:512:flags=neighbor")
    if not (OUT / "03_分割与模板分析.mp4").exists():
        encode(ANALYSIS / "frames/frame_%04d.png", OUT / "03_分割与模板分析.mp4")
    (internal / "00_先看这里.txt").write_text(README, encoding="utf-8-sig")
    (internal / "进展说明草稿.txt").write_text(MESSAGE, encoding="utf-8-sig")
    shutil.copy2(ANALYSIS / "metrics.csv", internal / "帧指标.csv")

    evidence = """# 展示包：来源与适用范围

本包仅整理已有数据，没有产生新轨迹、重训世界模型或填写人工标签。

## 展示片段

- 运行：`ep0_s43_bilateral_inward_then_hold`，初始 episode 0，seed 43。
- 原始数据：`experiments/stress_rollouts/runs/ep0_s43_bilateral_inward_then_hold/capture/20260922T063933_994d7c/trajectory.hdf5`。
- 分析：`analyses/stress_batch_v2_20260922/ep0_s43_bilateral_inward_then_hold/`。
- 401 张 RGB 图像与 400 次动作，图像分辨率 128 × 128；先 100 步方向输入，再以相同目标继续推进 300 步。
- 视频从保存的帧编码为 H.264，原始观看版以最近邻放大至 512 × 512；没有对物体施加几何变形。
- 原始 HDF5 SHA-256：`%s`。
- 分析分数采用完整逐帧版本。最大值 0.5747126 位于帧 96；不混用更早的独立采样拟合数值。
- 播放器 9.6 秒对应帧 96，15.2 秒对应帧 152。播放时长不是物理时间。

## 工作量口径

| 数据 | 轨迹 | 图像帧 | 分析 |
|---|---:|---:|---|
| 短轨迹 | 8 | 623 | 全量 |
| 长时轨迹 | 4 | 1,204 | 每 10 个模型步采样，共 124 帧 |
| 压力轨迹 | 4 | 1,604 | 全量 |
| 新增脚本数据合计 | 16 | 3,431 | 2,227 帧全量 + 124 个长时采样 |

另保留原先 23 帧 / 22 动作的人工操作模型录像；它不计入新增脚本数据，也不等同于真实机器人摄像。鼠标按钮、录制与保存流程已验证；实体键盘长按的完整端到端验证尚未完成。人工键盘采集与脚本采集需分开记录。

## 方法与限制

- 粉色 HSV 分割；固定模板的四个尺寸；每帧拟合二维平移与旋转。
- 分数为 1 - mask IoU，并附面积变化、边界距离等诊断。
- 黄色八点由模板给出，不是八点检测网络的独立输出。
- 高残差不能单独证实物理形变；遮挡、分割、模糊、视角都可能影响测量。
- 人工标注尚未开始，无经过人工验证的阈值或准确率。复核页面只是已有工具，不代表团队已决定采用标注路线。
- 小规模低分辨率合成对照：`experiments/native_shape_benchmark/results_verified/summary.json`，首次评估保留的 16 个姿态组，中位残差：模糊 0.0701924，竖杆加宽 15%% 为 0.0653729。不是实际视频准确率。
- 每帧调整模板尺寸的探索会吸收已知增宽，因此当前保留固定尺寸作为基线。独立角点、遮挡、真实图与重建等补充探索已留在项目目录，本包只选关键例子展示。

## 此次讨论的目的

确定下一阶段的工作重点：人工采集、固定模板分析、关键点方法，或小规模人工验证。没有预设标注任务；没有将包自动发送给任何人。
""" % sha(RAW)
    (internal / "来源与范围.md").write_text(evidence, encoding="utf-8")
    package_public_files()


if __name__ == "__main__":
    if sys.argv[1:] == ["--package-only"]:
        package_public_files()
    else:
        main()
