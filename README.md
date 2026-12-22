# Final Project Submission — Branch Guide

> **The final project is on the [`ood-detect`](https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/ood-detect) branch, not on this one.**
>
> **Catching Broken Dreams: Visual Consistency-Guided Reinforcement Learning in World Models**
> Tiansheng Dai, Yiru Wu

| go to | link |
|---|---|
| **Final Project Codebase** (`ood-detect` branch) | https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/ood-detect |
| **Final Report PDF** | https://github.com/hyperion0831/cv-world-model-anomaly-detection/blob/ood-detect/paper_rss2027/main.pdf |
| **Dream Checks & Detectors** (`ood/`) | https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/ood-detect/ood |

| branch | what it has |
|---|---|
| [`ood-detect`](https://github.com/hyperion0831/cv-world-model-anomaly-detection/tree/ood-detect) | Final project: experiment code, detector scripts and weights, and the final report (source and PDF). Its README has the code map and lists what is not included |
| `main` (this branch) | Milestone 1: literature reading notes and early exploration (teleoperation, MPPI, template fitting, five-frame GRU) |

The two branches have separate histories. Everything below describes the Milestone 1 material only; statements such as "not yet
implemented" refer to that stage.

---

# CV Course Project

[英文文献调研笔记](docs/literature-review/) · [下载 PDF](docs/literature-review/reading-notes.pdf)。29 篇关于世界模型与生成视频物理错误的原始研究，按减错方法和评测方式整理。

我们研究 Interactive World Simulator 生成视频中 T 形物体的形状稳定性和运动一致性。仓库包含手动操作与录制、脚本采集、T 分割与模板拟合、五帧 GRU 训练评分，以及已有诊断实验。

早期评分版使用固定尺寸模板对齐后的 `1 - IoU > 0.1` 时扣 1 分。运动网络输入连续五个观测的位置和角度，判断它们是否接近真实录像中提取的状态序列。两种分数分开计算；定位不可靠时不输出运动分数。

## 11 月 1 日：多起点数据与检测

新增八个起点、24 条生成轨迹和 997 个五帧样本，训练运动 GRU 与运动＋形状 GRU。加入形状信息后，三个种子都识别了 17 个有效测试形变规则候选；但两条测试引导轨迹仅有 1/22 和 4/22 个窗口能评分。乱序 AUROC 只有 0.514，完整保持轨迹仍有 7/22 个可评分窗口报警。下一步先处理分割覆盖、运动样本幅度和生成正常参考不足的问题。

[结果与数据规模](docs/anomaly_v2_results_20261101.md) · [方法与复现命令](docs/anomaly_v2.md) · [实际汇总数值](docs/anomaly_v2_results_20261101.json)

完整录像、特征、权重和逐样本预测保存在本地 `outputs/anomaly_v2_20261101/`；运行入口和本轮汇总在仓库中。

## 9 月冻结结果

- [进展说明](artifacts/20260928/Progress_20260928.pdf)
- [操作片段](artifacts/20260928/02_模型生成录像.mp4)、[形状与运动评分](artifacts/20260928/03_形状与运动评分.mp4)、[明显形状变化与扣分](artifacts/20260928/06_形状扣分示例.mp4)
- [实验数据与字段说明](artifacts/20260928/04_实验数据/数据说明.md)

冻结结果：中、大幅合成扰动的开发留出集上，GRU 平衡准确率为 84.53%，运动突跳 baseline 为 91.20%；GRU 尚未超过 baseline。0.5–2 像素的小位置扰动上，GRU AUROC 约 0.515。这些标签表示原序列与程序扰动，并非经人工确认的物理异常。已有 13 段生成录像中，2250 帧有 1256 帧得到运动评分，994 帧因窗口不足或位姿质量不足没有评分。

## 复算评分，不需要 GPU

需要 Python 3.11。以下命令在仓库根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/scoring.py evaluate
.\.venv\Scripts\python.exe scripts/scoring.py score --all-clips
.\.venv\Scripts\python.exe scripts/scoring.py extract-demo
```

macOS/Linux 将 `.\.venv\Scripts\python.exe` 换成 `.venv/bin/python`。新输出写到 `outputs/`，不会覆盖冻结结果。完整命令见[评分与训练](docs/scoring.md)。CPU 与原 GPU 结果可能有浮点差异；测试集判定的复算检查及已知验证阈值边界差异见该说明。

## 操作世界模型并录制

这部分需要 NVIDIA CUDA GPU、官方源码与 PushT 权重。Windows 入口：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\SETUP_ENV.ps1 -DownloadAssets
.\START_PUSHT.cmd
```

安装脚本按固定版本接入官方源码和数据；首次下载约 1.20 GB 模型与初始化资源。按 `W/A/S/D` 控制左臂，`I/J/K/L` 控制右臂，`R` 开始或保存录制。更多按键、环境与数据格式见[操作与录制](docs/runtime.md)。GPU 推理没有在此次仓库整理中重新运行；原运行环境与新环境的验证范围分别注明。

## 批量采集和分析

已增加 [MPPI 目标位姿规划](docs/mppi.md)和 [SAM 3形变轨迹采集](docs/sam_mppi.md)：前者沿用HSV/ICP的位置与角度目标；后者用SAM轮廓差异引导搜索，保存完整原图、精确动作、分割和候选预测，并提供随机动作与hold对照。

多起点采集、真实乱序数据构造与两种 GRU 训练见[本轮入口](docs/anomaly_v2.md)。

安装完整运行环境后，先查看 GPU 是否空闲，再执行采集：

```powershell
nvidia-smi
.\.venv\Scripts\python.exe experiments/scripted_rollouts/generate.py
.\.venv\Scripts\python.exe -m shape_analysis.batch --manifest experiments/scripted_rollouts/dataset_manifest.json --template config/template.json --output analyses/scripted_new
```

`stress_rollouts` 和 `long_horizon` 包含更长的按键与保持序列。动作名称只表示采集意图；是否真正接触 T，需要看连续原始画面。采集器保留已完成和中断的运行，不覆盖已有记录。各目录的用途与旧实验输入见[实验源码说明](docs/experiments.md)。

## 目录

```text
local_runtime/                 手动操作、官方模型适配、录像保存
mppi/                          MPPI、世界模型预测及目标位姿 reward
shape_analysis/                分割、模板拟合、形状与遮挡测量、复核工具
experiments/temporal_scorer/    五帧样本、GRU、训练、评分与 baseline
experiments/anomaly_v2/         按来源分组的乱序/形变样本与运动/形状 GRU
experiments/                   已有采集及诊断实验源码
scripts/                       可移植的安装、下载和评分入口
tools/                         原报告、视频和交付构建工具
config/                        固定模板、数据来源与版本
examples/                      接触片段及形状变化片段的原始 HDF5
artifacts/20260928/             冻结的报告、视频、数据和评分网络权重
docs/                          使用方法与复现范围
```

完整真实录像与世界模型权重按固定下载地址获取，不提交到 Git。运行环境、缓存、私有工作记录和聊天材料不在仓库中。已接入目标位姿规划与SAM反馈形变采集；VLM微调、RL训练和世界模型重训尚未实现。

## 来源

世界模型来自 [Interactive World Simulator](https://github.com/WangYixuan12/interactive_world_sim)，固定 commit `3ba69b41d070d7a56e79c287da5b24a7d90742aa`。原网络和权重保持原样；本项目补充操作录制及独立视觉评分。机器人几何文件的来源与许可证保留在 `local_runtime/assets/`，其他依赖说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
