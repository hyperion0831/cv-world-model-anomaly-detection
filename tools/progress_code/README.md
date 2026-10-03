# 代码怎么运行

这里是我们这版 T 形状分析、五帧 GRU 和运动突跳 baseline 的代码。数据和权重在旁边的 `04_实验数据/`，整个压缩包一起解压，保留这两个文件夹的相对位置即可。

## 环境

使用 Python 3.11。在 `05_代码` 中打开终端，先建环境。Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

下面的 `python` 指这个环境中的 Python；Windows 可直接替换成 `.\.venv\Scripts\python.exe`。macOS / Linux 用 `python3.11 -m venv .venv`，之后用 `.venv/bin/python` 执行相同的安装和运行命令。

这些命令默认使用 CPU，复算已有分数不需要 GPU。原网络在 PyTorch 2.7.1 + CUDA 12.8 环境训练；需要重新用 GPU 训练时，使用已装好对应 CUDA 版 PyTorch 的环境。

## 先复算现有结果

```powershell
python run.py evaluate
python run.py score --all-clips
```

第一条用保存的权重、阈值和 baseline 参数重算验证集、测试集，结果在 `outputs/evaluate/`。第二条重算包内 13 段录像的形状与运动分数，结果在 `outputs/score/`。本机 CPU 复算时，GRU 测试分数与原 GPU 结果的最大差约 0.0000124，测试判定全部相同；验证集中有一个贴着阈值的样本改变了判定。这里仍使用原阈值，不重新选参数。

只想看当前演示片段，运行 `python run.py score`。给另一个已经提取好位置和角度的 CSV 打分：

```powershell
python run.py score --metrics "你的目录/metrics.csv" --output outputs/another_clip
```

新结果都写入新目录；目录已经存在时，换一个 `--output` 即可。程序不会用新结果覆盖 `04_实验数据` 中保存的原实验。

所有相对参数路径都以 `run.py` 所在的 `05_代码` 目录为起点。

## 从画面重新提取 T

```powershell
python run.py extract-demo
```

这会分析 `examples/left_push.hdf5`，输出到 `outputs/extract-demo/`，可以打开其中的 `report.html` 看分割、模板和逐帧测量。这个 HDF5 就是包内演示视频对应的生成片段，保留了原始 91 帧。固定 T 模板在 `config/template.json`，不会在每一帧重新调整尺寸。

提取完成后可以继续打分：

```powershell
python run.py score --metrics outputs/extract-demo/metrics.csv --output outputs/extracted_scores
```

第 18–44 帧因位姿质量筛选没有运动分数，这个版本仍会保留空值。加入代码没有改变这一处理。

如果要从官方真实录像提取位姿：

```powershell
python run.py extract-real --input "你的目录/episode_0.hdf5" --output outputs/real_episode
```

输入需要包含 `obs/images/camera_1_color` 和 `timestamp`，程序按原流程中心裁剪、缩放到 128×128 后处理。15 段真实原录像合计约 2.43 GB，包里提供已提取的位姿；原录像的固定下载地址、版本和 SHA256 在 `config/official_sources.json`，需要重新提取时再下载。

## 重建样本和训练

```powershell
python run.py rebuild-data
python run.py train --device cpu --output outputs/new_training
```

`rebuild-data` 从 `04_实验数据/poses/` 重建正负样本，写入 `outputs/rebuild-data/`。原序列为正样本，程序修改一个位置值、一个角度或加入噪声生成负样本；整段录像划分、随机种子和扰动幅度见 `experiments/temporal_scorer/protocol.json`。

`train` 默认使用包里保存的 `04_实验数据/samples/dataset.npz`。要用刚重建的样本，添加 `--dataset outputs/rebuild-data/dataset.npz`。训练设置沿用原实验，最多 100 轮，按验证集选择权重和阈值。使用 GPU 时先检查 `nvidia-smi`，确认没有其他任务占用，再把 `--device cpu` 改成 `--device cuda`。重新训练的权重和结果会另存，不替换现有模型。

## 改代码从哪里看

| 文件 | 内容 |
|---|---|
| `shape_analysis/segmentation.py`、`geometry.py` | T 的颜色分割、固定模板的位置和角度拟合 |
| `shape_analysis/metrics_v2.py`、`analyze.py` | 形状测量、逐帧结果和可视化 |
| `experiments/temporal_scorer/extract_states.py` | 官方真实录像的裁剪、位姿提取和质量筛选 |
| `experiments/temporal_scorer/dataset.py` | 连续五帧窗口、正负样本构造 |
| `experiments/temporal_scorer/model.py` | 七维输入特征、GRU、加载权重打分 |
| `experiments/temporal_scorer/train.py` | 训练、验证集选阈值；`fit_baseline` / `baseline_scores` 是运动突跳 baseline |
| `experiments/temporal_scorer/score.py` | 将网络应用到录像，保留无法评分的位置 |
| `run.py` | 连接包内数据和上述实现的运行入口 |

运行时使用 `run.py`；原实验脚本中的默认目录属于原项目布局。算法和参数沿用原版，分享版只补了路径入口，并更新了旧分析网页的标题和下一步说明。

已有的代码检查也一起保留了：

```powershell
python experiments/temporal_scorer/test_dataset.py
python experiments/temporal_scorer/test_model.py
```

五帧是五个观测、四次相邻变化。网络比较的是原序列和合成扰动，分数不是物理合法性的概率；完整字段说明见 `../04_实验数据/数据说明.md`。
