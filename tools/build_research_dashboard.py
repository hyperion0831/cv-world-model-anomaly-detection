"""Build the local research handoff from saved results; never generate labels."""
from __future__ import annotations

from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def rebase_links(text, prefix, *, markdown=False):
    """Render root-relative template links relative to the output document."""
    pattern = r"(\]\()([^)]+)(\))" if markdown else r"((?:href|src)=['\"])([^'\"]+)(['\"])"
    def replace(match):
        link = match[2]
        if link.startswith('#') or urlsplit(link).scheme:
            return match[0]
        return match[1] + prefix + link + match[3]
    return re.sub(pattern, replace, text)


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def build(*, dashboard_only=False):
    native = read("experiments/native_shape_benchmark/results_verified/summary.json")
    batch = read("analyses/scripted_batch_v2_20260922/batch_summary.json")
    pairs = read("experiments/real_vs_reconstruction/summary.json")
    plane = read("experiments/plane_rectification/summary.json")
    review = read("reviews/pilot_79_frames_20260922/manifest.json")
    qa = read("shape_analysis/validation/integration_validation.json")
    groups = {x["group"]: x for x in native["summaries"] if x["split"] == "heldout"}
    chinese = {
        "rigid_pose": "只有平移 / 旋转",
        "rigid_color_brightness": "只有颜色 / 亮度变化",
        "rigid_blur": "只有高斯模糊（σ = 1 px）",
        "deform_stem_15pct": "竖杆确实加宽 15%",
        "deform_bar_30pct": "横杠确实加宽 30%",
        "deform_bend_4px": "竖杆确实弯折 4 像素",
        "occlusion_orange": "橙色物体遮挡",
        "occlusion_gray": "灰色物体遮挡",
    }
    comparison = "\n".join(f"| {label} | {groups[key]['shape_error']['median']:.4f} | {groups[key]['tolerant_shape_error']['median']:.4f} |" for key, label in chinese.items())
    paired_delta = next(x for x in pairs["paired_delta_summaries"] if x["template_mode"] == "shared_human_v1")["shape_error"]
    real = next(x for x in pairs["image_family_summaries"] if x["template_mode"] == "shared_human_v1" and x["image_family"] == "real_capture_reference")["shape_error"]
    rectified = next(x for x in plane["paired_delta_summaries"] if x["image_family"] == "real_capture_reference" and x["condition"] == "assumed_plane_rectified")["shape_error"]
    timestamp = datetime.now(timezone.utc).isoformat()
    long_path = ROOT / "experiments/long_horizon/analysis_summary.json"
    long_ready = long_path.is_file()
    ablation_ready = (ROOT / "experiments/flexible_template_ablation/README.md").is_file()
    stress_ready = (ROOT / "experiments/stress_rollouts/analysis_summary.json").is_file()
    stress_full_ready = (ROOT / "analyses/stress_batch_v2_20260922/index.html").is_file()
    manual_ready = (ROOT / "reviews/manual_mask_pilot_20260922/manual_masks.html").is_file()
    additional_runs = [run for relative in ("experiments/long_horizon/analysis_summary.json", "experiments/stress_rollouts/analysis_summary.json") if (ROOT / relative).is_file() for run in read(relative)["runs"]]
    generated_frames = batch["frame_count"] + sum(run["frames"] for run in additional_runs)
    generated_runs = batch["run_count"] + len(additional_runs)
    full_analysis_frames = batch["frame_count"] + (read("analyses/stress_batch_v2_20260922/batch_summary.json")["frame_count"] if stress_full_ready else 0)
    review_count = len(review["cases"]) + sum(len(read(relative)["cases"]) for relative in ("reviews/long_horizon_32_frames_20260922/manifest.json", "reviews/stress_30_frames_20260922/manifest.json") if (ROOT / relative).is_file())
    long_text = "另完成 **4 条 × 300 步的长时间运行，共 1,204 帧**，固定每 10 步采样一次形状拟合，共 124 次。两个恒定目标运行的采样轮廓残差均不超过约 0.065，但最终拟合中心相对初始位置偏移约 7 像素、转角变化约 −22°。不使用模板的独立分割质心/PCA 检查同样发现位置与转角变化，因此不是单纯的拟合优化假象。模型确实持续推进；这不同于 GUI 无输入时暂停。初始速度与接触状态未知，不能直接称为物理错误。[长时间实验与动作检查](experiments/long_horizon/README.md) · [32 帧复核](reviews/long_horizon_32_frames_20260922/review.html)。" if long_ready else "长时间运行实验正在单独补充；当前结论不依赖尚未完成的结果。"
    ablation_text = "**6. 每帧重新调尺寸会吸收想检测的变化。** 预先选定的 4 个开发姿态中，竖杆加宽 15% 的固定模板残差中位数为 0.0634，允许重新调尺寸后降至 0.0062；横杠加宽 30% 为 0.1537 → 0.0066。估计尺寸本身能够保留某些变化信息，但模糊也会使估计的竖杆宽度偏小。这是保持固定模板作为主测量的直接依据。[可变模板对照](experiments/flexible_template_ablation/README.md)" if ablation_ready else ""
    report = f"""# CV Course Project：2026-09-22 实验记录

整理：{timestamp}。本页记录 2026-09-22 已有实验，没有重新运行实验。

> 当前安排：先用[进展压缩包](handoff/Progress_20260922.zip)用于讨论后续工作，人工标注暂缓。下文标注流程和扩展实验是历史建议；最新安排见[项目续接说明](PROJECT_CONTEXT_FOR_NEXT_CHAT.md)。

## 我们到底在做什么

目标是做一个 **T 形状一致性评估工具**：你操作世界模型，工具保存视频和动作，从每一帧找出粉色 T，对齐位置与转角，尽量分离刚体运动，再测量轮廓有没有变化。最终希望回答：模型生成的物体是否能保持刚性，以及哪些操作更容易出现可见形状异常。

项目初始流程已经实现：操作 → 录制 → 分割 T → 固定尺寸模板拟合 → 每帧分数与可视化。现在需要验证这些分数是否与人看到的形变一致。模糊、遮挡和分割错误也会让分数升高，因此每帧另记可见性和分割质量。

论文的推 T 成功率评估关心是否到达目标位置；本项目关心 T 自身的形状。八个点是 T 轮廓的六个凸角与两个凹角。拟合模板自带八点，并不代表从图像检测出了八个真实角点。[论文与代码依据](research/20260922_methods/METHODS_FOR_progress.md)

## 先打开这三个入口

1. [总览网页](research/index.html)：所有结果的统一入口。
2. [你的原始 23 帧录像分析](analyses/human_clip_v2_20260922/report.html)：看绿色分割是否沿着 T、黄色模板是否跟着转动。
3. [79 帧人工试标页面](reviews/pilot_79_frames_20260922/review.html)：原图与相邻帧一起看，独立选择形状、遮挡和分割三个标签。填自己的名字，导出 JSON 保存；另一位标注者使用同一页面独立标注并导出另一份。标签初始为空，程序没有替你们作判断。当前显示场景与来源，展开信息还可看到采样原因，因此是开发试标工具，不是严格盲测界面。

开始实际操作仍用 `START_PUSHT.cmd`；录完用 `ANALYZE_LATEST.cmd`。本轮没有更换或训练官方世界模型。

当前对外材料是[进展压缩包](handoff/Progress_20260922.zip)，内含一页 PDF 和两个视频。旧试标包与旧进度草稿已归档，不属于当前对外材料。

## 本轮做成了什么

| 工作 | 已有结果 | 用途 |
|---|---|---|
| 统一模板的生成视频分析 | {batch['run_count']} 条脚本轨迹，{batch['frame_count']} 帧 | 比较不同推动方式；明确标为脚本生成 |
| 原生分辨率对照 | 24 个姿态组 × 8 种条件 = 192 图 | 区分栅格、模糊、颜色、遮挡、已知形变的影响 |
| 独立角点提取 | 原 192 图 + 新 8 姿态组 × 8 条件 | 检查“八点检测”在 128 像素画面上的可用性 |
| 真实图与重建图配对 | 5 段真实视频，共 50 对 / 100 图 | 单独检查编码 / 解码的测量变化（不含动态生成） |
| 平面透视校正 | 同一 50 对图，另加 18 个已知投影对照 | 检查透视是否能解释高残差 |
| 遮挡线索实验 | 橙色与深色线索、阴影反例 | 提示人工复核，保留误报和漏报 |
| 人工复核与汇总 | {len(review['cases'])} 帧，来自 {len(review['sources'])} 段录制 | JSON 导入/导出、按人汇总、多人一致性 |

{long_text}

另完成 **4 条 × 400 步的持续输入压力轨迹，1,604 帧**。两条相向推进轨迹在第100帧附近的采样原始残差分别约0.566和0.594，轮廓明显变窄；同时存在遮挡、碎片和后期画面边界问题。这提供了较强的复核候选，尚未赋予物理形变标签。四条协议事先固定，输入达到范围边界后的实际目标不再移动，也有单独记录。[压力实验](experiments/stress_rollouts/README.md) · [30帧重点复核](reviews/stress_30_frames_20260922/review.html)。

随后补完全部1,604帧的生产分析，见 [四条压力轨迹的完整逐帧报告](analyses/stress_batch_v2_20260922/index.html)。两个相向推进片段的全量分析最大残差分别为0.5730（第105帧）与0.5747（第96帧）。相比独立采样拟合，全量版本额外使用上一帧位姿作为优化候选；84个共同采样点中50个分数相同、34个更低，最大差0.02065，没有更高的分数。两个版本分别保存，不能混用峰值。加上最初623帧，共2,227帧完整分析，长时间实验另有124个采样拟合。

## 主要发现

**1. 单独用 1−IoU 不能可靠判定形变。** 原生 128×128 图里的 T 只有约 33 像素宽。下面是第一次评估时保留的 16 个姿态组，各条件的中位数；同一姿态的八个条件相互配对，不能当作 128 个独立样本。

| 条件 | 原始 1−IoU | 忽略 1 像素内差异后的残差 |
|---|---:|---:|
{comparison}

仅 σ = 1 px 的高斯模糊造成的误差可以高于竖杆加宽 15% 的误差。加 1 像素容差后，16 个加宽 15% 的例子又全部得到零容差残差。这是低分辨率下噪声与微小形变的冲突；不能靠把曲线压低就宣称检测更好。[实验、图和原始指标](experiments/native_shape_benchmark/README.md) · [交互切换同姿态条件](research/20260922_summary/confound-explorer.html)

**2. 数出八个角点既非必要条件，也非充分条件。** 新生成的 8 个姿态中，只有 3 个正常 T 得到“8 点且 2 个凹角”，而 7 个竖杆加宽的 T 仍满足这个数目。角点坐标可作辅助测量；“是不是八点”本身不能充当形变标签。[独立角点实验](experiments/native_shape_benchmark/corner_results/summary.json)

**3. 真实相机图也有较大残差。** 50 张真实图使用同一模板时，中位 1−IoU 为 {real['median']:.4f}，最大为 {real['max']:.4f}。重建图减真实图的逐对差值，中位数为 {paired_delta['median']:+.6f}。这些值包含分割、遮挡和模板校准偏差，不能解释为物理尺寸误差；也不能据此证明重建完全没有影响。[真实与重建对照](experiments/real_vs_reconstruction/README.md)

**4. 透视校正暂不加入默认分析。** 在“物体平面平行于标定平面”的假设下校正，真实图的原始残差反而中位增加 {rectified['median']:.4f}；已知投影的合成对照则能改善。说明公式在假设成立时有效，但本批数据没有显示收益。[透视实验](experiments/plane_rectification/README.md)

**5. 深色线索可以找到橙色检测漏掉的遮挡，也会把深阴影当成遮挡。** 因此只保留为研究诊断，不据此擦掉轮廓误差或自动确认可见性。[遮挡实验](experiments/occlusion_diagnostics/README.md)

{ablation_text}

**7. 总体排序成绩会掩盖细小变化的失败。** 对已看过的合成数据做回顾性判别时，原始残差在三类已知形变对五类干扰条件的 AUROC 为 0.815，但单独的 15% 竖杆加宽仅为 0.445。按开发干扰样本的 95 分位固定阈值后，四种指标都漏掉全部 16 个细小增宽案例。这个阈值只用于解释实验，没有加入生产流程；合成类别比例也不是实际视频的异常比例。[逐条件结果与预先固定的计算策略](experiments/synthetic_discrimination/README.md)

**8. 直接测尺寸也没有消除模糊干扰。** 另外预先固定了新种子、8 个新姿态 × 8 条件，共64张图。四个估计尺寸相对已知参考的欧氏偏差除以33，其组中位数在高斯模糊条件为0.0378，竖杆增宽15%为0.0352。尺寸量可作补充，但不是无需验证的新判定器。配对减去同姿态原始图可以改善解释，而真实视频通常没有这样一张完全匹配的反事实参考图。[新鲜参数诊断](experiments/parametric_diagnostics/README.md)

## 数据是什么，哪些还没有

官方 mini 中 5 个 HDF5 已与官方完整真实机器人数据核对：五个文件 SHA-256 一致。它们是真实 ALOHA 录像，有相机、机器人状态和标定参数；没有 T 的逐帧形变标签、分割真值或可直接使用的 T 位姿真值。[来源核查](research/20260922_methods/DATA_ORIGIN.md)

脚本生成数据与人工操作录像分别保存。你原先的 23 帧录像是**人工操作世界模型生成的画面**，与真实 ALOHA 相机录像不同；原文件保持原样。79 帧复核队列包含全部 23 帧及 56 个脚本候选；部分候选根据高残差选出，因此这不是可用于估计自然异常发生率的随机测试集。

今晚已查看全部五个初始 episode，应把它们视为探索/开发数据。之后要做独立测试，需要提前保留新的初始 episode；同一初始图像换随机种子生成的多段视频不能跨开发与测试集合。

曾检查能否直接回放官方真实动作并逐帧比较预测。当前公开加载器使用观测状态的 FK 表示，而非直接使用存储的控制指令；配置命名和索引对齐还有未解差异。因此只保存了审计记录，**没有运行或宣称完成严格对齐的真实动作回放**。这不影响当前本地 GUI 自己录制的图像/动作对齐约定。[回放可行性审计](experiments/recorded_action_replay/README.md)

## 后续工作

先各自标同一小批画面，例如从复核页开始的 20 帧。每帧分别回答：轮廓是否疑似改变、是否被遮挡、绿色分割是否可靠。不清楚就保留不确定；不要看见高分就标异常。然后比较分歧，明确你们愿意称为“形变证据”的标准，再完成这一轮。

之后录制普通推动、转动、双臂挤压，保留每种操作的一整段视频。算法同时查看时间均匀采样和高残差候选。先验证明显且可见的异常能否被找到，以及正常帧为何误报，再决定是否需要新分割模型或学习式关键点检测。

复核 JSON 可以用下面命令校验并汇总；输出目录必须是新目录，示例文件名替换为各自导出的实际文件：

```powershell
.\\.venv\\Scripts\\python.exe -m shape_analysis.annotation_io --manifest reviews\\pilot_79_frames_20260922\\manifest.json --labels annotator_a_labels.json annotator_b_labels.json --output reviews\\agreement_round1
```

后续规模与判断标准见 [课程实验执行方案](research/20260922_methods/EXPERIMENT_DESIGN.md) 和 [方法与标注协议](research/20260922_methods/METHODS_FOR_progress.md)。其中新增两个初始 episode、正式盲标和人工 mask 是待执行计划，不是今晚完成的实验。最终课程要求、提交格式和评分标准尚未提供；项目工作安排不等同于课程正式要求。

已经另备好 [12帧手工可见轮廓试标页](reviews/manual_mask_pilot_20260922/manual_masks.html)。它从空白开始，由人沿原图勾画可见部分；不会预填算法轮廓。没有完成任何实际人工 mask 标注。导出后，可用 `shape_analysis.compare_manual_masks` 比较“自动分割/自动位姿”“人工可见轮廓/原自动位姿”“人工可见轮廓/重新拟合位姿”，检查误差可能来自哪里；三者差值不是可加和的因果分解。用法见 [分析说明](shape_analysis/README.md)。

## 验证记录与边界

独立核验了 623 帧的保存 mask 与 CSV 指标、1,246 帧 MP4 解码、79 个复核样本的源图一致性及 251 个复核图像资源。缺失 T、无效帧号、错误来源校验值和异常时间戳有对应检查。官方源码保持干净，模型、配置、五个官方 HDF5 和原始人工录像校验值保持一致。[集成验证记录](shape_analysis/validation/integration_validation.json)

复核页 JavaScript 的标签保存、时间戳、清空、JSON 导入导出逻辑通过 DOM 桩测试；当前没有连接浏览器，实际浏览器点击流程尚未验证。未创建任何人工标签、未宣称异常检测准确率，也未对外发送或提交课程作业。

历史 623 帧批次使用的四个分析源码快照已按运行前 SHA-256 精确保存；后续输入检查修复不改写旧结果。[历史源码](research/code_snapshots/scripted_batch_v2_20260922/README.md)
"""
    report = rebase_links(report, "../../", markdown=True)
    if not dashboard_only:
        (ROOT / "research/20260922_summary/RESEARCH_REPORT.md").write_text(report, encoding="utf-8")
    table = "".join(f"<tr><td>{html.escape(label)}</td><td>{groups[key]['shape_error']['median']:.4f}</td><td>{groups[key]['tolerant_shape_error']['median']:.4f}</td></tr>" for key, label in chinese.items())
    research_links = [
        ("原生分辨率：正常与形变对照", "experiments/native_shape_benchmark/results_verified/paired_gallery.png", "experiments/native_shape_benchmark/README.md"),
        ("真实画面与重建画面对照", "experiments/real_vs_reconstruction/episode_3_paired_contact_sheet.png", "experiments/real_vs_reconstruction/README.md"),
        ("相机透视校正", "experiments/plane_rectification/paired_score_comparison.png", "experiments/plane_rectification/README.md"),
    ]
    galleries = "".join(f"<details><summary>{title}</summary><p><a href='{note}'>实验记录</a> · <a href='{img}' target='_blank'>打开完整图片</a></p><img loading='lazy' src='{img}' alt='{title}'></details>" for title, img, note in research_links)
    extras = ""
    if long_ready:
        extras += "<p><a href='experiments/long_horizon/README.md'>新增：四条 300 步长时间生成实验</a> · <a href='reviews/long_horizon_32_frames_20260922/review.html'>32 帧补充复核</a></p><p>恒定动作目标下，轮廓仍接近模板，但位置与角度逐渐改变。独立质心与主轴检查支持画面确实在变化；这不是已确认的物理错误。</p>"
    if ablation_ready:
        extras += "<p><a href='experiments/flexible_template_ablation/README.md'>新增：每帧重新调模板尺寸的对照</a></p>"
    extras += "<p><a href='research/20260922_summary/confound-explorer.html'>交互切换：同一姿态下的模糊、遮挡和形变</a> · <a href='experiments/synthetic_discrimination/README.md'>合成数据中的判别能力与漏检</a></p>"
    extras += "<p><a href='experiments/parametric_diagnostics/README.md'>新姿态上的尺寸参数诊断</a> · <a href='experiments/recorded_action_replay/README.md'>真实动作回放为何暂未执行</a></p>"
    extras += "<p><a href='handoff/Progress_20260922.zip' download>当前进展压缩包</a> · <a href='archive/README.md'>旧稿与旧试标包（内部归档）</a></p>"
    if stress_ready:
        extras += "<details open><summary>重点候选：持续相向推进后的轮廓变化</summary><p>两条相向推进轨迹在完整逐帧分析中的最大残差约0.573与0.575。可见轮廓明显变窄，附近也有机器人遮挡；先复核原图与前后文，再判断原因。下图标的是较早的独立采样分数，与全量拟合有小幅差异。</p><img src='experiments/stress_rollouts/runs/ep0_s42_bilateral_inward_then_hold/analysis/pre_post_contact_sheet.png' alt='压力测试的原始时间序列'><p><a href='experiments/stress_rollouts/README.md'>协议与结果</a> · <a href='reviews/stress_30_frames_20260922/review.html'>30帧重点复核</a></p></details>"
    if stress_full_ready:
        extras += "<p><a href='analyses/stress_batch_v2_20260922/index.html'>四条压力轨迹的完整逐帧分析与播放</a></p>"
    if manual_ready:
        extras += "<p><a href='reviews/manual_mask_pilot_20260922/manual_masks.html'>手工勾画可见轮廓：12帧空白试标页</a></p>"
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CV Course Project · 已有结果</title><style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:#0d1724;color:#e7eef6;font:17px/1.8 system-ui,'Microsoft YaHei',sans-serif}}main{{max-width:1080px;margin:auto;padding:45px 24px 75px}}.eyebrow{{font-size:13px;letter-spacing:.17em;color:#76d8c7}}h1{{font-size:clamp(28px,5vw,44px);line-height:1.3;margin:12px 0 20px}}h2{{margin-top:40px;font-size:25px}}p{{color:#bac9da}}strong{{color:#f3f7fb}}a{{color:#7ce4d0}}.actions,.stats{{display:flex;gap:14px;flex-wrap:wrap;margin:24px 0}}.actions a{{display:block;text-decoration:none;background:#1e786e;border:1px solid #63b5a9;padding:13px 18px;color:white;border-radius:8px}}.actions a.secondary{{background:#223249;border-color:#405876}}.stats>div{{flex:1;min-width:160px;padding:18px;background:#18273b;border-radius:9px}}.stats b{{display:block;font-size:28px}}.stats span{{font-size:14px;color:#b6c6d9}}.note{{border-left:4px solid #e5b863;background:#2b2b30;padding:15px 20px}}.workflow{{background:#18273b;padding:17px 22px;border-radius:9px;font-size:18px}}table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{padding:11px;text-align:left;border-bottom:1px solid #314257}}th{{color:#85dacb}}details{{margin:16px 0;background:#18273b;padding:16px;border-radius:8px}}summary{{cursor:pointer;font-weight:600}}img{{max-width:100%;height:auto;background:white;border-radius:5px}}.small{{font-size:13px;color:#91a7bf}}li{{margin:9px 0}}code{{font-size:14px;overflow-wrap:anywhere}}@media(max-width:600px){{main{{padding:24px 16px}}th,td{{padding:8px 4px}}}}
</style></head><body><main><div class="eyebrow">CV COURSE PROJECT · 2026 / 09 / 22</div><h1>让 T 移动，也检查它有没有变形。</h1><p>你们的 CV 项目现在有了一条可运行的流程：录下世界模型的画面，找到粉色 T，对齐位置与转角，尽量分离刚体运动，再逐帧检查它的轮廓。</p><div class="workflow">操作与录制 → 分割粉色 T → 固定模板对齐 → 测量误差 → 讨论下一步</div>
<div class="actions"><a href="analyses/human_clip_v2_20260922/report.html">① 看你已有录像的分析</a><a href="handoff/Progress_20260922.zip">② 当前进展压缩包</a><a class="secondary" href="analyses/scripted_batch_v2_20260922/index.html">③ 看不同推动方式</a></div>
<div class="stats"><div><b>{generated_frames:,} 帧</b><span>{generated_runs} 条新脚本生成轨迹</span></div><div><b>{full_analysis_frames:,} 帧</b><span>完整逐帧分析，长时实验另有采样</span></div><div><b>50 对</b><span>真实图与编码器/解码器重建图</span></div><div><b>{review_count} 帧</b><span>已准备的复核队列，标注暂缓</span></div></div>
<p class="note"><strong>现在能测量轮廓变化，尚不能把高分自动判为形变。</strong><br>实验已经显示：正常 T 的模糊、遮挡和颜色变化也会提高误差。当前先整理结果，讨论下一步；人工标注尚未开始，也没有被安排为当前任务。</p>
<h2>先看这个结果：模糊也能比小形变得分更高</h2><p>下表是 16 个姿态组的中位数。每组只有条件改变，姿态保持配对。数值越低只表示越接近模板。</p><table><thead><tr><th>图像发生了什么</th><th>原始 1−IoU</th><th>1 像素容差残差</th></tr></thead><tbody>{table}</tbody></table><p>容差能压低像素边缘的影响，也让这批“竖杆加宽 15%”的细小变化全部得到零容差残差。因此保留两种测量，先看原图，再解释分数。</p>
<h2>“八个点”究竟是什么</h2><p>T 的标准轮廓有八个角点。报告里的黄色八点来自拟合模板；另做的独立图像角点检测发现，正常低分辨率 T 也可能多点或少点，而变宽后的 T 仍然可能有八点。判断形状需要比较几何位置，不能只数点。</p>
<h2>已经做过的对照</h2>{galleries}{extras}
<h2>接下来待讨论</h2><p>继续改固定模板方法、尝试直接检测图像角点，还是做人工标注，需要结合项目目标确定。已有复核工具保留在 reviews/，无需现在开始填写。</p>
<h2>研究记录与复现</h2><p><a href="research/20260922_summary/RESEARCH_REPORT.md">完整中文研究记录</a> · <a href="research/20260922_methods/progress_BRIEF.md">历史阶段简报</a> · <a href="research/20260922_methods/DATA_ORIGIN.md">官方数据来源核查</a> · <a href="research/20260922_methods/METHODS_FOR_progress.md">实验与标注方法</a></p><p><a href="START_HERE.md">启动与录制说明</a> · <a href="shape_analysis/README.md">分析与导出说明</a> · <a href="shape_analysis/validation/integration_validation.json">独立验证记录</a> · <a href="PROJECT_CONTEXT_FOR_NEXT_CHAT.md">当前续接说明</a> · <a href="research/20260922_summary/WORK_LOG.md">历史工作日志</a></p><p class="small">人工操作世界模型得到的 23 帧录像、官方模型和官方代码保持原样。所有结果留在本地；没有自动提交或发送。网页文件与脚本逻辑已检查，实际浏览器点击流程尚未验证。更新 {html.escape(timestamp)}。</p></main></body></html>"""
    temporal_report = "experiments/temporal_scorer/runs/20260927_v1/assessment/index.html"
    if (ROOT / temporal_report).is_file():
        latest = f'<p class="note"><strong>2026-09-27：五步运动评分器已完成第一版。</strong><br>真实录像提取位置和角度，自动构造正负样本，再用 GPU 训练小网络；形状残差大于 0.1 的扣分单独保留。<a href="{temporal_report}">打开新结果：网络与简单规则比较、已有录像评分</a>。下方保留 9 月 22 日的形状实验。</p>'
        page = page.replace('<div class="actions">', latest + '<div class="actions">', 1)
        page = page.replace('当前先整理结果，讨论下一步；人工标注尚未开始，也没有被安排为当前任务。', '当前采用 0.1 经验扣分规则，并新增五步运动评分；没有制作人工标签。')
        page = page.replace('<h2>接下来待讨论</h2><p>继续改固定模板方法、尝试直接检测图像角点，还是做人工标注，需要结合项目目标确定。已有复核工具保留在 reviews/，无需现在开始填写。</p>', '<h2>当前工作</h2><p>五步评分器的第一版已完成。自动扰动测试中，小网络尚未超过简单跳变规则；后续改进需结合小扰动漏检和真实录像覆盖率。已有人工复核工具留作历史工具，不安排填写。</p>')
    packages = sorted(p for p in (ROOT / "handoff").glob("Progress_*.zip")
                      if re.fullmatch(r"Progress_\d{8}\.zip", p.name))
    if packages:
        page = page.replace("handoff/Progress_20260922.zip", "handoff/" + packages[-1].name)
    page = page.replace("属于开发试标。", "属于开发试标，不是严格盲测。")
    page = rebase_links(page, "../")
    (ROOT / "research/index.html").write_text(page, encoding="utf-8")

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            self.links += [value for key, value in attrs if key in ("src", "href") and value]

    links = Links()
    links.feed(page)
    missing = [x for x in links.links if not urlsplit(x).scheme and not (ROOT / "research" / unquote(urlsplit(x).path)).is_file()]
    validation = {"checked_utc": timestamp, "html_resource_count": len(links.links), "missing_resources": missing, "browser_interaction_verified": False, "integration_validation_passed": qa.get("passed"), "long_horizon_included": long_ready, "flexible_template_ablation_included": ablation_ready, "stress_samples_included": stress_ready, "stress_full_reports_included": stress_full_ready, "manual_mask_tool_included": manual_ready}
    out = ROOT / "research/validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dashboard_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    if missing:
        raise ValueError(f"Missing dashboard links: {missing}")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dashboard-only', action='store_true', help='Refresh navigation while preserving the historical experiment report')
    build(dashboard_only=parser.parse_args().dashboard_only)
