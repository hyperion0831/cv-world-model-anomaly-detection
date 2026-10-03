# 形状分析和运动评分

我们分别计算每帧的形状残差和连续五个观测的运动分数。形状分支用颜色分割和固定 T 模板；运动分支用已训练的 GRU。两者保持独立，当前没有接入世界模型训练或控制器。

## 安装评分环境

使用 Python 3.11，在仓库根目录打开终端。Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux 用 `python3.11 -m venv .venv`，后续用 `.venv/bin/python`。macOS 安装 `torch==2.7.1` 时使用默认 PyPI 源，不加 CPU wheel 的 `--index-url`。

下面的 `python` 指安装好依赖的这个环境。评分和 CV 提取使用 CPU；世界模型运行需要另一组依赖，见仓库的运行说明。已有 CUDA 版 PyTorch 环境可以直接复算，无需为了这些命令换成 CPU 版。

## 复算现有结果

```powershell
python scripts/scoring.py evaluate
python scripts/scoring.py score --all-clips
```

`evaluate` 读取 `artifacts/20260928/04_实验数据/samples/dataset.npz` 和 `model/best.pt`，使用保存的网络阈值、baseline 阈值和归一化尺度，输出验证集、开发留出集指标及逐窗口预测。结果在 `outputs/evaluate/`。

`score --all-clips` 重算保存的 13 段生成录像的逐帧分数，输出到 `outputs/score/`。省略 `--all-clips` 时只计算随附的左侧推 T 演示片段。给新的位姿 CSV 评分：

```powershell
python scripts/scoring.py score --metrics outputs/new_analysis/metrics.csv --output outputs/new_scores
```

所有相对参数路径都从仓库根目录解析，不随终端工作目录变化。输出只能使用仓库 `outputs/` 中的新子目录；已有目录会被拒绝，需要换一个 `--output`。保存的 `artifacts/` 不会被这些入口覆盖。

2026-09-28 原实验的开发留出结果：GRU AUROC 0.93527、平衡准确率 0.84533；运动突跳 baseline 为 1.0、0.912。网络目前没有超过 baseline。这个留出集此前用于探索，不是新的盲测集。

此前在 Windows CPU 上复算，1500 项测试判定与原 GPU 结果相同，GRU 分数最大差为 0.0000124；验证集有一个贴着阈值的样本改变判定。复算仍使用原阈值，不重新选参数。

## 从录像提取 T

```powershell
python scripts/scoring.py extract-demo
python scripts/scoring.py score --metrics outputs/extract-demo/metrics.csv --output outputs/extracted_scores
```

第一条分析 `examples/left_push.hdf5` 的原始 91 帧，使用 `config/template.json` 中的固定模板尺寸。打开 `outputs/extract-demo/report.html` 可以查看原图、分割、模板和逐帧测量。

对自己保存的生成录像，传入对应的 `trajectory.hdf5`：

```powershell
python scripts/scoring.py extract-demo --input recordings/your_capture/trajectory.hdf5 --output outputs/your_analysis
```

真实相机录像使用另一个入口：

```powershell
python scripts/scoring.py extract-real --input data/episode_0.hdf5 --output outputs/real_episode
```

输入需包含 `obs/images/camera_1_color` 和 `timestamp`。程序将 RGB 图像中心裁成正方形，用 `INTER_AREA` 缩放到 128×128，再提取位姿。15 段真实原录像合计约 2.43 GB，仓库保存了已提取的位姿；原录像的固定版本、下载地址和 SHA256 在 `config/official_sources.json`。

## 两种分数如何计算

形状残差为分割区域与刚性对齐后的固定 T 模板之间的 `1 − IoU`。残差严格大于 0.1 时，本帧形状扣分为 1，否则为 0；残差缺失时不填分数。图中的八个点是拟合模板的顶点。0.1 是当前采用的经验规则，遮挡和分割误差也可能触发它。

运动输入为连续五个 `(cx_px, cy_px, angle_deg)`，对应四次相邻变化。位置在 128×128 图像坐标中，x 向右、y 向下，角度按顺时针方向计。每帧有七维特征：相对首帧的 x/y 位移、相对角度的正弦与余弦减 1、相邻 x/y 位移，以及环绕处理后的角度变化。位移除以 128，角度增量除以 180 度。GRU 隐藏维度为 32，最后一步接线性层和 sigmoid，共 3969 个参数。

运动突跳 baseline 使用同样五个位姿，取四项统计：最大相邻位移、最大相邻角度变化、最大位置二阶差分、最大角度二阶差分。四项分别除以训练正样本的 95%、95%、90%、90% 分位数尺度，再取最大值 `m`，得到分数 `1 / (1 + m)`。尺度下限为 0.001，分类阈值在验证集上确定。

GRU 高分表示更接近训练中的原序列，低分表示更接近合成扰动。`motion_penalty = 1 - consistency_score`。两种运动分数都不等于物理合法性的概率；与 baseline 的比较检验的是学习出的评分函数是否优于这些运动统计。

五个观测必须连续且全部通过位姿质量筛选。残差大于 0.2、面积过小、分割组件异常、贴边、遮挡提示或位姿缺失等情况会使运动分数缺失；不跨过缺帧补窗口。0.2 是位姿筛选阈值，与 0.1 的形状扣分阈值用途不同。演示片段第 18–44 帧没有运动分数，空值按原样保留。完整字段见[数据说明](../artifacts/20260928/04_实验数据/数据说明.md)。

## 重建样本和重新训练

```powershell
python scripts/scoring.py rebuild-data
python scripts/scoring.py train --device cpu --output outputs/new_training
```

样本构造从保存的 15 段真实录像位姿 CSV 出发。官方 train 0–7 用于训练，8–9 用于验证；5 段官方 val 作为已探索过的开发留出。每个原窗口为正样本，修改位置、角度或加入噪声生成一个负样本。划分、种子和扰动幅度在 `experiments/temporal_scorer/protocol.json`，没有人工异常标签。

`rebuild-data` 写入 `outputs/rebuild-data/`。`train` 默认使用保存的原 `dataset.npz`；要训练重建的样本，添加 `--dataset outputs/rebuild-data/dataset.npz`。沿用 Adam、学习率 0.001、weight decay 0.0001、batch size 128，最多 100 轮，按验证 BCE 选择权重，再按验证平衡准确率选择阈值。

GPU 训练使用装有相应 CUDA 版 PyTorch 的环境，先运行 `nvidia-smi` 检查其他工作，再将 `--device cpu` 改成 `--device cuda`。重新训练会保存为新结果，不替换随附模型。

## 代码入口和检查

- `shape_analysis/segmentation.py`、`geometry.py`：颜色分割、固定模板拟合。
- `shape_analysis/metrics_v2.py`、`analyze.py`：形状测量和分析网页。
- `experiments/temporal_scorer/extract_states.py`、`dataset.py`：真实录像位姿和训练窗口。
- `experiments/temporal_scorer/model.py`、`train.py`：GRU、训练和 baseline。
- `experiments/temporal_scorer/score.py`：生成录像评分和缺失处理。
- `scripts/scoring.py`：适配当前目录布局的运行入口；计算实现和参数沿用原实验。

```powershell
python experiments/temporal_scorer/test_dataset.py
python experiments/temporal_scorer/test_model.py
```

GitHub Actions 在 CPU 上执行这些检查，并复算保存的模型和样本。它不训练网络，不生成新世界模型录像。
