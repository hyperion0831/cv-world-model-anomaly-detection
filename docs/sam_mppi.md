# SAM 3 引导的形变轨迹采集

我们在冻结的世界模型里搜索动作，希望得到物体形状发生变化的生成轨迹。SAM 3负责读取轮廓，MPPI根据轮廓差异选择动作。原来的目标位姿入口保留在 `scripts/run_mppi.py`，新入口是 `scripts/collect_deformation.py`。

## 输入与reward

输入是原始HDF5中的十帧RGB、机械臂末端位置和基座变换。参考形状直接取最后一张真实上下文的SAM mask，运行中固定，不预设T的八个角点。当前提示为 `pink object`。

对预测轮廓只拟合旋转和平移，不缩放参考形状。残差为对齐后的 `1-IoU`。先测初始重建帧的残差作为基值，再用 `clip(当前残差 - 基值, 0, 0.6)` 作reward。初始真实帧和模型重建帧分别保存。

空mask、低置信度、边界截断、九宫格跨格、严重碎裂、异常面积和遮挡线索的reward为-10。另从初始物体建立Lab颜色模型；若与SAM区域相连的同色区域有超过25%未被覆盖，标记可能漏分，避免搜索器把漏掉T分支当形变。该检查不补mask。全部阈值及颜色统计随结果保存，新物体需要检查这些条件是否适用。

候选末帧每九张拼图调用SAM；实际执行帧逐张分割。每步从当前动作的hold控制点开始，原MPPI采样与更新公式不变。候选使用相同模型噪声，执行另设种子，避免额外搜索改变执行噪声。最后一轮没有有效候选时执行hold，并留下原因。

## 运行

使用已有IWS完整环境和SAM 3环境。SAM在独立常驻进程中运行，两个模型共享同一块GPU，避免更改现有环境的依赖。SAM环境需能运行固定版本官方图片预测器；本次使用torch 2.7.1+cu128、bf16和1008输入。源码与权重的固定版本写在示例配置里，运行时核对。

复制 `config/sam_mppi_example.json` 到自己的配置文件，填写 `SAM_ENV`、`SAM_SOURCE`、`SAM_WEIGHTS`。Linux的Python路径通常是环境下的 `bin/python`；路径均相对启动目录，也可用绝对路径。世界模型和HDF5可沿用[已有环境](runtime.md)下载的文件。

```powershell
nvidia-smi
python scripts/collect_deformation.py --config config/my_sam_mppi.json --out outputs/sam_mppi/run_01
python scripts/report_deformation.py --run outputs/sam_mppi/run_01 --out outputs/sam_mppi/report_01
python scripts/export_deformation_samples.py --manifest outputs/sam_mppi/report_01/samples_manifest.json --out outputs/sam_mppi/samples_01
```

先把配置中的steps设为2检查入口，再用新目录做完整试采集。示例比较两种子、每种子三条30步轨迹：guided按SAM reward规划；random用同样的候选分布但固定取第一个候选，不看reward；hold维持机械臂位置但每步照常推进世界模型。三者共用上下文和执行噪声种子。`wm_chunk=1`用于候选共同噪声控制。

## 数据和样本

每条轨迹保存 `trajectory.hdf5`、`raw.mp4`、`frame_scores.json` 和 `summary.json`。HDF5包含无叠加RGB、原精度归一化/世界坐标动作、SAM mask、对齐参考以及十帧来源。对应关系是 `images[i] -- actions[i] --> images[i+1]`。所有候选原图、候选动作和SAM全部候选也保留，运行失败时已经执行的数据仍会落盘。

报告展示完整轨迹和三方法对比。`samples_manifest.json`提供五帧候选窗口：五帧均通过质量检查、末帧残差增加至少0.1、最后三帧中至少两帧达到该条件。相邻窗口会重叠；划分数据时必须按源轨迹分组。候选清单中的 `visual_review: pending`表示尚需核对画面，不把它当作人工真值。可见形变复核结果另存，不覆盖规则分数。

检查命令：`python -m unittest discover -s tests -v`。`scripts/validate_deformation.py`可按原帧复算全部执行反馈，并核对SAM、候选归档与动作对齐。实际运行配置、来源哈希、模型版本和输出保存在每个运行目录。

## 2026-10-31 试采集结果

输入为官方val/episode_3的0–9帧，初始重建残差0.02429。第一轮使用种子0、1，N=9、H=5、K=2、两轮更新、sigma=0.1、delta_lim=0.1，每方法30步；三种方法都没有达到候选门槛，连续原图中的T主要移动和旋转。

第二轮保留reward和筛选条件，改用种子2、H=8、K=3、sigma=0.35、delta_lim=0.25，每方法40步，配置见`config/sam_mppi_wide_example.json`。

| 方法 | 有效帧 | 规则候选帧 | 五帧候选窗口 | 采集耗时 |
|---|---:|---:|---:|---:|
| SAM引导MPPI | 41/41 | 38 | 37 | 345.1秒 |
| 随机动作 | 41/41 | 5 | 2 | 15.5秒 |
| 固定动作 | 36/41 | 0 | 0 | 15.5秒 |

引导轨迹第4帧起，T竖杆缩短，随后成为带孔的不规则块，变化持续到第40帧；SAM始终跟着中央目标。随机轨迹的两个窗口只有短暂轮廓变化，单独保留为待进一步检查的候选。固定动作中的T保持完整。本轮引导搜索找到了更持续的形变；这是同一起点的开发试验，后续需要换更多起点检查。

同时，强动作下机械臂也消失或变成粉色残影。这批数据包含整个场景的生成失稳，训练检测器时可能学到机械臂失真等线索。37个引导窗口相互重叠，和2个随机窗口来自同一原始episode，必须保持同一数据分组。它们使用规则弱标签和单独的画面复核记录，未并入原GRU训练集。

本次使用本地RTX5080 Laptop，未改模型权重。39项CPU控制测试通过；小规模入口、第一轮和第二轮分别通过168、2450和1612项独立数据核验。原始运行位于`outputs/sam_mppi_deformation_20261031/`，包括失败诊断、两轮完整对照和39窗口的NPZ导出。
