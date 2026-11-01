# 乱序与形变样本的五帧检测

这一轮把正常录像、乱序片段和 MPPI 生成的形变片段放到同一套训练流程中，比较只看运动与同时看运动、形状的两个小型 GRU。世界模型和 SAM 3 权重保持固定；训练的是后面的异常检测器。

本轮已完成，结果见[11月1日数据与检测](anomaly_v2_results_20261101.md)。

## 数据来源与分组

使用已有真实 PushT 数据中的八个 episode，每段取前 200 帧。训练使用官方 train 的 0、1、2、3；验证使用 train 的 8、9；测试使用官方 mini val 的 0、1。先固定这 4/2/2 个来源，再切窗口。同一个 episode 的原始录像、乱序副本和全部生成轨迹始终在同一组。10 月 31 日用于试采集的 val episode 3 不进入本轮训练与测试。

每个来源按 9、29、49、79 的固定顺序检查起点。SAM 参考轮廓或初始重建不合格时才尝试下一个起点；已经完成的轨迹无论是否出现形变都保留。原始图像中心裁剪、缩放到 128×128，处理方式沿用世界模型输入。

真实录像与生成轨迹的执行帧都采用 SAM 3 单图分割，提示为 `pink object`。MPPI 内部评估多个候选末帧时仍用九宫格。这样，检测器看到的真实与生成 mask 使用同一种分割方式。

五帧样本分为四类，`label=1` 表示本轮构造的异常，`label=0` 表示正常参考：

- `real_normal`：真实录像中的连续五帧。五帧分割都有效，原始时间戳严格递增。以两帧为步长取窗口。
- `shuffle`：把上述同一组五帧重新排列，RGB 和 mask 使用完全相同的置换。排除原顺序、完全倒放，以及在 mask 或最终特征上没有产生变化的置换。不会改像素、替换帧或加噪声。每个保留窗口记录原始帧号和置换，乱序后的动作转移没有赋予伪造值。
- `generated_normal`：生成轨迹的连续五帧全部有效，且每帧形状残差相对初始重建的增加量均不超过 0.05。
- `deformation`：生成轨迹的连续五帧全部有效，末帧残差增加量至少 0.1，最后三帧中至少两帧达到 0.1。生成窗口步长为一帧。

未通过分割质量检查的窗口、生成数据中落在两种规则之间的窗口均不参与训练。`metadata.json` 按来源记录总帧数、有效帧数、各类样本数和剔除原因；缺少分数不会被当成正常。形变标签来自上述固定规则，评价反映对这类弱标签的识别，连续原图的检查另外保存。

另用连续原图检查 SAM 是否仍然圈着原物体。明确切到机械臂残影等其他目标的帧记录在质量清单中，包含来源、轨迹、模式、种子、帧号与原因，`review_type` 为 `assistant_visual_quality_review`。这项检查只判断 mask 的目标身份，不给画面补正常或异常标签。先保留未加清单的规则数据，再用 `--quality-exclusions` 生成筛选后的新数据；原 mask 和分数保持不变。已经因原分割规则无效的窗口先计入原剔除项，其余含错目标帧的窗口单列为 `generated_identity_excluded_windows`，并保存清单 SHA256。

## 多起点形变采集

每个来源执行 guided、random、hold 三条 25 步轨迹。guided 使用 SAM 反馈选择动作，random 使用同一动作采样范围但不根据 reward 挑选，hold 保持当前位置并继续推进世界模型。八个来源的执行种子固定为 101–108，各自三种方法共用执行噪声设置。

沿用上次扩大动作探索的参数：9 个候选、预测 8 步、3 个控制点、2 轮更新，`sigma=0.35`、`delta_lim=0.25`、`beta=0.7`、`reward_weight=200`。参考轮廓只做旋转和平移对齐，reward 使用残差超过初始重建的部分，截断到 0–0.6。分割无效时 reward 为 −10。具体反馈与质量检查见 [SAM 与 MPPI 采集](sam_mppi.md)。

采集器保留每条轨迹的原始 RGB、SAM mask、精确动作、逐帧反馈、候选预测和运行配置。窗口的对应关系仍是 `images[i] -- actions[i] --> images[i+1]`。采集失败和没有得到形变的来源都进入结果清单。

## 输入特征与模型

每帧从目标 mask 得到 18 维特征，网络不读取整张 RGB、机器人或背景，也不输入 reward、残差、SAM 置信度、来源编号或标签。

前 7 维描述运动：相对首帧的质心位移、相对主轴角的正余弦、相邻质心位移和相邻主轴角变化。坐标按 128 像素归一化。这里的方向来自 mask 二阶矩的无向主轴，以 180° 为周期并用双角表示；它与旧版固定 T 模板给出的朝向不同，不能区分主轴相同、朝向相反的两个姿态。

后 11 维描述形状：相对初始参考的面积对数比、归一化周长对数比、solidity 差、偏心率差及七个 Hu 矩差。Hu 矩先使用固定变换 `sign(h) × log1p(abs(h)/1e-12) / 30`，避免接近零的数值误差被直接取对数放大。这些特征由当前 mask 和固定参考 mask 计算；生成样本的规则残差只保留作分析。

两个模型均为隐藏维度 32 的单层 GRU，加一个线性输出层：

- `motion_gru` 输入五帧的前 7 维运动特征。
- `shape_motion_gru` 输入同样五帧的全部 18 维特征。

两者使用相同样本、划分和训练参数。特征均值、标准差仅从训练组计算，标准差下限为 0.001。Adam 学习率 0.001、weight decay 0.0001、batch size 64，最多 100 epoch，验证损失连续 12 epoch 没有改善时停止。随机种子为 11、22、33，每个模型分别训练三次。

损失按标签、标签内的样本类型、类型内的来源依次平衡权重，减少某一条长轨迹的大量重叠窗口对训练的支配。checkpoint 取验证组加权 BCE 最低的一次，分类阈值取验证组平衡准确率最高的一处；测试组不参与这两个选择。输出分数越高，越倾向于本轮定义的异常类。

同时计算两个固定公式的对照。`motion_jump` 使用五帧位置和主轴角的一阶、二阶差分最大值，按训练正常样本的分位数归一化；`shape_motion_rule` 再加入残差增加量。后者直接使用了形变标签的构造依据，所以单列为规则一致性检查，不把它的标签一致率当成独立检测准确率。

## 复现入口

环境沿用 [运行环境](runtime.md) 和 [SAM 配置](sam_mppi.md)。准备两个本地 JSON：

- `config/anomaly_sources.local.json`：复制 [八来源配置](../config/anomaly_sources_example.json)，把八个 `source_hdf5` 改为本机绝对路径。来源编号、4/2/2 划分和文件 SHA256 已填好；train 与 mini val 中同名的 episode 是不同文件。
- `config/sam_mppi.local.json`：复制 `config/sam_mppi_wide_example.json`，填写世界模型 checkpoint、官方代码、SAM Python、源码与权重的绝对路径。

缓存脚本读取 `source_id`、`split`、`source_hdf5`；示例中的 `sha256` 用于核对这次实验的原文件，下面命令先检查它。缓存脚本输出带有 `real_cache`、`reference_mask` 的 manifest，采集脚本再补上 `generated_runs`，最后把这份 manifest 交给数据构建脚本。数据构建时会自行计算源文件与缓存哈希，不需要手填 `source_sha256`。

以下是复现命令，输出目录须为新目录。Windows 项目根目录与协作仓库分开指定；代码在仓库，原始数据和既有运行环境在项目根目录。

```powershell
$project = 'D:\Life in NYU\26fall\cv\group project'
$repo = Join-Path $project 'github\cv-world-model-anomaly-detection'
$python = Join-Path $project '.venv\Scripts\python.exe'
$run = Join-Path $repo 'outputs\anomaly_v2_reproduce_01'
Set-Location $project

$sources = Get-Content -LiteralPath "$repo/config/anomaly_sources.local.json" -Raw | ConvertFrom-Json
foreach ($source in $sources.sources) {
    $actual = (Get-FileHash -LiteralPath $source.source_hdf5 -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
    if ($actual -ne $source.sha256) { throw "Source file differs: $($source.source_id)" }
}
nvidia-smi
& $python "$repo/scripts/cache_anomaly_masks.py" --sources "$repo/config/anomaly_sources.local.json" --sam-config "$repo/config/sam_mppi.local.json" --out "$run/real_masks" --frames 200
& $python "$repo/scripts/collect_anomaly_sources.py" --manifest "$run/real_masks/manifest.json" --base-config "$repo/config/sam_mppi.local.json" --out "$run/collection" --project-root $project
& $python "$repo/experiments/anomaly_v2/data.py" --manifest "$run/collection/manifest.json" --out "$run/dataset_rule" --seed 20261101 --real-stride 2
# 根据连续原图检查保存 quality_exclusions.json 后，再生成供训练使用的数据。
& $python "$repo/experiments/anomaly_v2/data.py" --manifest "$run/collection/manifest.json" --out "$run/dataset" --seed 20261101 --real-stride 2 --quality-exclusions "$run/quality_exclusions.json"
nvidia-smi
& $python "$repo/experiments/anomaly_v2/train.py" --dataset "$run/dataset/dataset.npz" --output "$run/training" --device cuda --seeds 11 22 33 --epochs 100 --patience 12 --batch-size 64
& $python "$repo/scripts/report_anomaly_v2.py" --dataset "$run/dataset" --training "$run/training" --collections "$run/collection/manifest.json" --out "$run/report" --ffmpeg '替换为现有FFmpeg可执行文件的绝对路径'
```

`dataset.npz` 保存特征和标签，`samples.json` 保存逐窗口的来源、帧号与置换，`metadata.json` 保存源文件哈希、划分与覆盖情况。原始 RGB 和 mask 留在缓存 NPZ 或轨迹 HDF5 中，通过样本记录可以逐值还原五帧输入。乱序样本的 `action_transition_valid=false`，不提供虚构的四步动作。

训练输出保留六份 checkpoint、逐 epoch 损失、逐样本预测、验证阈值和各类评价。结果分别查看乱序与真实正常的区分、形变与生成正常的区分，以及生成正常的误报率；整体数值同时给出逐来源结果和三次种子的变化。报告入口还检查完整保持轨迹中的灰区报警，使用 FFmpeg 输出 H.264 视频。实际样本数量见数据清单，训练数值见 `training/summary.json`。
