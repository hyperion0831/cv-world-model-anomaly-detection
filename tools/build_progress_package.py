"""Present frozen results with paired videos, actual data and runnable code."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATE = "20260928"
OUT = ROOT / f"handoff/Progress_{DATE}"
PDF = ROOT / f"output/pdf/Progress_{DATE}.pdf"
WORK = ROOT / f".cache/progress_{DATE}"
RUN = ROOT / "experiments/temporal_scorer/runs/20260927_v1"
CLIP = "ep0_s42_left_horizontal"
CAPTURE = ROOT / f"experiments/scripted_rollouts/runs/{CLIP}/capture/20260922T055729_1589c3"
ANALYSIS = ROOT / f"analyses/scripted_batch_v2_20260922/{CLIP}"
SCORES = RUN / f"assessment/applications/scripted_batch_v2_20260922__{CLIP}/frame_scores.csv"
PUBLIC = (f"Progress_{DATE}.pdf", "02_模型生成录像.mp4", "03_形状与运动评分.mp4")
FFMPEG = ROOT / ".cache/progress_showcase_deps/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def render_videos():
    import cv2
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    scores = rows(SCORES)
    metrics = rows(ANALYSIS / "metrics.csv")
    frame_count = len(scores)
    assert frame_count == len(metrics) and frame_count > 0
    assert [int(r["frame"]) for r in scores] == list(range(frame_count))
    threshold = read(RUN / "evaluation.json")["network"]["validation"]["threshold"]
    regular = lambda size: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    bold = lambda size: ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", size)
    ffmpeg_commands = []

    def encode(target, size):
        command = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-n",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                   "-r", "10", "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-threads", "2", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(target)]
        ffmpeg_commands.append(command)
        return subprocess.Popen(command, stdin=subprocess.PIPE)

    raw_encoder = encode(OUT / PUBLIC[1], (512, 512))
    score_encoder = encode(OUT / PUBLIC[2], (1200, 880))
    backgrounds = {i for i in (0, 4, 12, 15, 20, 30, 40, 50, frame_count-1) if i < frame_count}
    with h5py.File(CAPTURE / "trajectory.hdf5", "r") as capture:
        frames = capture["observations/images"]
        assert frames.shape == (frame_count, 128, 128, 3)
        for i, (score, metric) in enumerate(zip(scores, metrics)):
            assert int(metric["frame"]) == i
            assert abs(float(metric["shape_error"]) - float(score["shape_residual"])) < 1e-12
            rgb = frames[i]
            original = Image.fromarray(rgb).resize((512, 512), Image.Resampling.NEAREST)
            # Reuse the stored annotated panel; don't refit or change measurements.
            with Image.open(ANALYSIS / f"frames/frame_{i:04d}.png") as old:
                # Existing frame footers vary with diagnostic text, while the
                # two image panels retain identical coordinates and size.
                assert old.width == 1072 and old.height >= 568, old.size
                assert np.array_equal(np.asarray(old.convert("RGB").crop((16, 56, 528, 568))), np.asarray(original))
                annotated = old.convert("RGB").crop((544, 56, 1056, 568))
            raw_encoder.stdin.write(original.tobytes())
            image = Image.new("RGB", (1200, 880), "#101b2a")
            draw = ImageDraw.Draw(image)
            draw.text((32, 18), "T 的形状与运动评分", font=bold(28), fill="#f3f7fb")
            draw.text((965, 27), f"原始帧 {i} / {frame_count-1}", font=regular(19), fill="#b4c4d7")
            draw.text((56, 69), "模型生成画面", font=regular(20), fill="#d6e4ef")
            draw.text((632, 69), "绿色：分割轮廓   黄色：固定模板", font=regular(20), fill="#d6e4ef")
            image.paste(original, (56, 105))
            image.paste(annotated, (632, 105))
            shape_flag = int(score["shape_penalty"])
            draw.rounded_rectangle((32, 640, 586, 801), radius=12, fill="#1c2d40")
            draw.rounded_rectangle((610, 640, 1168, 801), radius=12, fill="#1c2d40")
            draw.text((52, 654), "这一帧的形状", font=bold(23), fill="#f3f7fb")
            draw.text((52, 695), f"残差 {float(score['shape_residual']):.4f}    规则：> 0.1 扣分", font=regular(21), fill="#d6e4ef")
            draw.text((52, 737), f"形状扣分：{shape_flag}", font=bold(23), fill="#f6c674" if shape_flag else "#6bdfcc")
            draw.text((632, 654), "最近五帧的运动", font=bold(23), fill="#f3f7fb")
            if score["motion_status"] == "available":
                value = float(score["motion_score"])
                flag = score["motion_flag"] == "1"
                draw.text((632, 695), f"一致性分数 {value:.3f}    阈值 {threshold:.3f}", font=regular(21), fill="#d6e4ef")
                status = "低于阈值，提示复核" if flag else "未触发运动提示"
                draw.text((632, 737), f"窗口 {i-4}–{i}：{status}", font=bold(21), fill="#f6c674" if flag else "#6bdfcc")
            elif score["motion_status"] == "need_five_observations":
                draw.text((632, 700), "需要连续 5 帧，当前未评分", font=regular(22), fill="#b4c4d7")
            else:
                draw.text((632, 695), "定位质量不足，当前未评分", font=regular(22), fill="#f6c674")
                draw.text((632, 737), f"窗口 {i-4}-{i}：含不可靠位姿", font=regular(20), fill="#b4c4d7")
            draw.text((32, 817), "分数越高越像训练中的原始序列；提示不等于已确认的物理错误。", font=regular(19), fill="#b4c4d7")
            draw.text((32, 847), "黄色八点来自模板拟合。按 10 fps 回放，播放时间不代表物理时间。", font=regular(17), fill="#8da5bd")
            score_encoder.stdin.write(image.tobytes())
            if i in backgrounds:
                image.save(WORK / f"scored_frame_{i:04d}.png")
    for encoder in (raw_encoder, score_encoder):
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")

    videos = []
    for name in PUBLIC[1:]:
        video = cv2.VideoCapture(str(OUT / name))
        count = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if name == PUBLIC[2] and count in backgrounds:
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(WORK / f"decoded_frame_{count:04d}.png")
            count += 1
        fps = video.get(cv2.CAP_PROP_FPS)
        video.release()
        assert count == frame_count and abs(fps-10) < 1e-6, (name, count, fps)
        videos.append({"file": name, "decoded_frames": count, "fps": fps, "sha256": sha(OUT / name)})
    write(WORK / "video_validation.json", {"status": "passed", "source_rgb_panels_exact_before_encoding": True,
          "annotated_panels": "Cropped unchanged from stored analysis PNGs", "score_rows_aligned": frame_count,
          "first_four_frames_unscored": all(r["motion_status"]=="need_five_observations" for r in scores[:4]),
          "unavailable_after_first_four": [int(r["frame"]) for r in scores[4:] if r["motion_status"] != "available"],
          "motion_flagged_frames": [int(r["frame"]) for r in scores if r["motion_flag"] == "1"],
          "videos": videos, "encoder_commands": ffmpeg_commands, "new_inference": False, "gpu_used": False})


def make_pdf():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle
    from pypdf import PdfReader
    from xml.sax.saxutils import escape

    pdfmetrics.registerFont(TTFont("Body", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Bold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    W, H, M = 595.276, 841.89, 40
    ink, teal, muted, line = map(colors.HexColor, ("#183247", "#087F86", "#526577", "#dbe6eb"))
    c = canvas.Canvas(str(PDF), pagesize=(W, H))
    c.setTitle("CV Course Project")
    c.setAuthor("CV Course Project")
    c.setSubject("T 的形状与运动评分：当前实现、结果和后续工作")
    boxes = []

    def text(x, top, value, size=10.5, bold=False, color=ink):
        c.setFont("Bold" if bold else "Body", size)
        c.setFillColor(color)
        assert x + pdfmetrics.stringWidth(value, "Bold" if bold else "Body", size) <= W-M+1, value
        c.drawString(x, H-top-size, value)

    def para(top, value, size=10.5, leading=18, limit=54, color=ink):
        p = Paragraph(escape(value).replace("\n", "<br/>"), ParagraphStyle("p",fontName="Body",fontSize=size,leading=leading,textColor=color,wordWrap="CJK"))
        _, height = p.wrap(W-2*M, 1000)
        assert height <= limit, (value, height, limit)
        p.drawOn(c, M, H-top-height)
        boxes.append({"top":top,"bottom":top+height,"text":value})
        return height

    def rule(top):
        c.setStrokeColor(line); c.line(M,H-top,W-M,H-top)

    text(M, 34, "CV Course Project", 25, True)
    text(460, 44, "2026.09.28", 9, color=muted)
    text(M, 76, "T 的形状与运动评分", 15, True, teal)
    rule(102)

    top = 115

    def body(value, *, gap=8, size=10.2, leading=16, color=ink):
        nonlocal top
        top += para(top, value, size=size, leading=leading, limit=100, color=color) + gap

    def heading(value):
        nonlocal top
        text(M, top, value, 12.5, True)
        top += 23

    body("目前已完成 T 的分割、固定模板拟合，以及打分网络的训练和应用。形状残差与运动分数分别计算，用于检查世界模型生成的录像。", gap=12)

    heading("运动评分：五帧 GRU 打分网络")
    body("逐帧分割 T，用固定模板估计位置和角度，再将连续 5 帧的位姿及其变化输入 GRU。真实录像的原片段为正样本，修改位置、角度或加噪声得到负样本。")
    body("训练后，网络对生成录像逐窗口评分，分数越高越接近原始运动片段。训练、验证和留出数据按整段录像划分；每个窗口为 5 个观测、4 次转移。",gap=12)

    heading("运动突跳基线（baseline）")
    body("在同样的五帧中，取位置与角度一阶、二阶差分的最大幅度，按训练原片段的分位数归一化。取归一化后的最大值 m，以 1 / (1 + m) 打分。两种方法的阈值均由验证集选择。",gap=10)

    comparison = [
        ["", "五帧 GRU", "运动突跳 baseline"],
        ["使用的数据", "连续五帧的位置、角度", "同样的连续五帧"],
        ["如何处理运动", "用相对位姿、逐步变化训练网络", "计算位置和角度的一阶、二阶差分，取最大幅度"],
        ["如何评分", "网络学习评分函数", "用训练数据确定归一化尺度，再按固定公式评分"],
    ]
    table_style = ParagraphStyle("comparison",fontName="Body",fontSize=9.5,leading=14,textColor=ink,wordWrap="CJK")
    cells = [[Paragraph(escape(cell),table_style) for cell in row] for row in comparison]
    table = Table(cells,colWidths=[82,196,W-2*M-278])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eff6f7")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LINEBELOW",(0,0),(-1,-1),0.5,line),
    ]))
    _, table_height = table.wrap(W-2*M,1000)
    table.drawOn(c,M,H-top-table_height)
    boxes.append({"top":top,"bottom":top+table_height,"text":"GRU / baseline comparison table"})
    top += table_height + 8
    body("比较的是学习出的评分函数是否优于手工运动统计，两者都使用五帧。",gap=12)

    heading("当前结果")
    body("在同一开发留出集上，区分原始片段与中、大幅合成扰动：",gap=5)
    evaluation=read(RUN / "evaluation.json")
    network=evaluation["network"]["test"]["balanced_accuracy"]*100
    baseline=evaluation["baseline"]["test"]["balanced_accuracy"]*100
    c.setFillColor(colors.HexColor("#eff6f7")); c.rect(M,H-top-24,W-2*M,24,fill=1,stroke=0)
    text(M+12,top+5,"方法",10,True); text(434,top+5,"平衡准确率",10,True)
    top += 27
    text(M+12,top,"五帧 GRU",10.5); text(450,top,f"{network:.1f}%",11.5,True)
    top += 21
    rule(top); top += 5
    text(M+12,top,"运动突跳基线",10.5); text(450,top,f"{baseline:.1f}%",11.5,True,teal)
    top += 21
    rule(top); top += 7
    body("GRU 目前没有超过基线，对 0.5-2 像素的位置扰动也接近随机。上述结果衡量合成扰动的识别能力，尚不能据此判断物理异常。",gap=12)

    heading("形状评分与下一步")
    body("形状残差为分割轮廓与对齐模板之间的 1-IoU，> 0.1 时扣 1 分。这是经验阈值，遮挡和分割误差也会触发。下一步先处理接触遮挡导致的位姿缺失，再检查负样本设置。",gap=9)
    body("视频 02 为左夹爪接触 T 并伴其转动的生成片段；03 叠加分析。第 18-44 帧因位姿质量不足未作运动评分。黄色八点来自模板拟合；实际数据和权重见 04_实验数据。",size=9.3,leading=14,color=muted,gap=0)
    assert top <= H-35, ("Content exceeds single-page reading area",top)
    c.showPage(); c.save()
    reader=PdfReader(PDF)
    extracted="\n".join(p.extract_text() for p in reader.pages)
    normalized="".join(extracted.split())
    assert len(reader.pages)==1
    for required in ("CV Course Project","84.5%","91.2%","运动突跳基线","连续 5 帧","一阶、二阶差分","验证集选择","如何处理运动","04_实验数据","打分网络的训练和应用"):
        assert "".join(required.split()) in normalized, required
    for forbidden in ("Yiru","yiru","艺如","队友","prompt","baseline 就是","这种处理连续数据的网络叫","10、11、12、40、14","并非全部训练数据","平衡准确率："):
        assert "".join(forbidden.split()) not in normalized, forbidden
    write(WORK / "pdf_validation.json", {"status":"passed","page_count":len(reader.pages),"paragraph_bounds":boxes,
          "content_checked":True,"render_review_pending":True,"pdf_sha256":sha(PDF)})


def package():
    sys.path.insert(0,str(ROOT))
    from tools.export_progress_data import export_data
    from tools.export_progress_code import export_code
    from tools.build_shape_penalty_video import PUBLIC_NAME as PENALTY_VIDEO, render_video
    shutil.copy2(PDF, OUT / PUBLIC[0])
    export_data(OUT / "04_实验数据", WORK / "data_export_validation.json")
    export_code(OUT / "05_代码", WORK / "code_export_validation.json")
    render_video(OUT / PENALTY_VIDEO, WORK / "shape_penalty_video_validation.json")
    assert {p.name for p in OUT.iterdir()} == set(PUBLIC) | {"04_实验数据", "05_代码", PENALTY_VIDEO}
    members = {p.relative_to(OUT).as_posix():p for p in OUT.rglob("*") if p.is_file()}
    zipped=ROOT/f"handoff/Progress_{DATE}.zip"
    assert not zipped.exists(), "Do not overwrite an existing finished package"
    with zipfile.ZipFile(zipped,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(members.items()): z.write(path,arcname=OUT.name+"/"+name)
    with zipfile.ZipFile(zipped) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={OUT.name+"/"+name for name in members}
        for name,path in members.items(): assert z.read(OUT.name+"/"+name)==path.read_bytes()
    assert PDF.read_bytes()==(OUT/PUBLIC[0]).read_bytes()
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"passed","zip":str(zipped),"zip_bytes":zipped.stat().st_size,
              "files":[{"file":name,"sha256":sha(path),"bytes":path.stat().st_size} for name,path in sorted(members.items())],
              "source_clip":CLIP,"source_hdf5_sha256":sha(CAPTURE/"trajectory.hdf5"),"source_scores_sha256":sha(SCORES),
              "evaluation_sha256":sha(RUN/"evaluation.json"),"internal_material_included":False,
              "pdf_three_copies_identical":True,"new_experiment":False}
    write(WORK/"package_validation.json",manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--video-worker",action="store_true"); args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if args.video_worker:
        render_videos(); return
    OUT.mkdir(parents=True,exist_ok=False)
    PDF.parent.mkdir(parents=True,exist_ok=True)
    assert not PDF.exists()
    assert sha(CAPTURE/"trajectory.hdf5")==read(ANALYSIS/"summary.json")["source_sha256"]
    subprocess.run([str(ROOT/".venv/Scripts/python.exe"),str(Path(__file__).resolve()),"--video-worker"],cwd=ROOT,check=True)
    make_pdf(); package()


if __name__=="__main__": main()
