# MPPI 目标位姿规划

这部分在冻结的 IWS 世界模型中规划推物动作。每轮采样多组动作，用模型预测末帧，读取 T 的位置和角度，按离目标的距离评分，再执行更新后方案的第一个动作。所有执行都发生在世界模型中。

四个文件保留收到的目录结构：

- `mppi/planner.py`：对样条控制点采样，并按 reward 加权更新。
- `mppi/pose.py`：HSV 分割、ICP 位姿估计和目标位姿 reward。
- `mppi/wm.py`：载入模型、编码真实上下文、预测与解码。
- `scripts/run_mppi.py`：闭环运行，保存视频和逐步结果。

## 运行

使用仓库已有的完整世界模型环境，安装步骤见[操作与录制](runtime.md)。`SETUP_ENV.ps1 -DownloadAssets` 会准备固定版本官方源码、checkpoint、配置和五段真实 val 录像。以下命令在本仓库根目录运行，先查 GPU 上是否有其他任务：

```powershell
nvidia-smi
python scripts/run_mppi.py --help
python scripts/run_mppi.py --ckpt interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt --hdf5 interactive_world_sim/data/mini/pusht/val/episode_0.hdf5 --frame 9 --goal 64 59 25 --steps 2 --n_sample 2 --horizon 3 --knots 2 --iters 1 --cv_workers 0 --chunk 1 --out outputs/mppi/smoke_01
```

这里的小参数用于检查入口。默认规划参数为 30 个候选、10 步预测、3 个控制点、30 轮更新和 50 步执行；完整运行前按显存调整 `--chunk`。`--goal` 依次是 128×128 图像中的目标中心 x、y 和角度（度）。输出目录必须是新目录。

已有官方源码放在别处时，加 `--upstream-root "官方仓库路径"`，并给 `--ckpt` 和 `--hdf5` 传对应路径。世界模型运行需要 CUDA：固定版本 IWS 在初始化注意力时会读取 GPU 属性。规划器和位姿/reward 的控制测试可在 CPU 上运行。此入口不会下载模型或数据。

输入 HDF5 需要 `obs/images/camera_1_color`、`obs/ee_pos`、`obs/world_t_robot_base`。`--frame` 是十帧真实上下文的最后一帧，至少为 9；后续从该帧继续预测。仅有 RGB 图像的演示短片不能用于这个入口。

## Reward 和输出

目前 reward 为 `-位置误差 / 图像对角线 - (1 - cos(角度误差))`；未检出 T 时为 -10。视频绿色轮廓表示目标位置和角度。`summary.json` 保存每步位姿、reward、归一化动作和规划耗时；位置误差不超过 4 像素且角度误差不超过 6 度时，`box_success` 为 true。这是生成画面中的目标到达判定。

当前用 HSV/ICP，尚未接 SAM 3 或形变寻优 reward。下一步是在这个入口上接入分割反馈来寻找异常轨迹；乱序负样本可从现有正常序列另行构造。当前 MP4 和 summary 用于检查规划，训练数据采集还需保存无叠加原帧、完整动作和样本来源。

## 本次兼容修改

`planner.py` 和 `pose.py` 保持原字节，MPPI 参数、reward、动作映射及样条更新方式不变。只在模型与运行入口中加入官方源码路径选择、Windows checkpoint 路径兼容、略过推理不用的验证指标、严格加载推理权重、提前解析帮助参数、新输出目录检查和视频写入检查。

上下文动作沿用收到的实现：把记录的 `ee_pos` 经左基座转换到世界坐标，再归一化；未采用手动操作入口的 FK 和每臂裁剪，两种初始化不能当作完全相同。模型保留十帧上下文和 MATH 注意力；实际 CM 推理次数由 `dyn_infer_steps`、`dec_infer_steps` 决定，并写入 summary，当前固定配置分别为 1 和 3。

CPU 控制测试：`python -m unittest discover -s tests -p test_mppi.py -v`。

2026-10-30：11项控制测试和命令帮助通过；五段真实录像的位姿读取通过。隔离CPU测试使用真实checkpoint和十帧上下文，完成两候选、三步预测、一轮更新和一步执行，成功保存两帧视频及逐步结果。测试只临时替代上游的GPU属性查询，正式CUDA命令尚未在本次运行。这个小规模检查未到达目标，验证的是载入、预测、规划、执行和输出能衔接起来。
