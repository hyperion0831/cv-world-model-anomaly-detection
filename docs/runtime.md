# 运行世界模型、操作与录制

这部分运行官方 Interactive World Simulator 的 PushT 预训练模型。我们在模型外加了 Windows 操作窗口和轨迹保存，随后用 CV 提取 T 的形状和位姿。画面由世界模型生成；这里没有接入真实机器人，也没有重新训练世界模型。

如果只想复算已有评分，按仓库首页运行评分示例即可，不需要下载世界模型。下面是从操作模型到保存新录像的完整入口。

## Windows 安装

需要 Git、Python 3.11，以及支持 CUDA 的 NVIDIA GPU 和驱动。交互推理固定使用 `cuda:0`；CV 分析和已有评分复算可以在 CPU 上运行。原项目曾在 Windows、Python 3.11、PyTorch 2.7.1+cu128 和 RTX 5080 Laptop 上运行；本次仓库整理没有在新机器重新安装整套环境或启动 GPU 推理。

在仓库根目录打开 PowerShell：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\SETUP_ENV.ps1
.\.venv\Scripts\python.exe -X utf8 scripts\download_assets.py
```

安装脚本创建仓库内的 `.venv`，安装 CUDA 版 PyTorch 和固定依赖，并取回指定版本的官方代码。第二条命令下载模型、配置和五个初始场景，共 9 个文件、1,204,646,269 字节，约 1.20 GB。下载来源和校验值固定在 `research/references/DOWNLOAD_MANIFEST.json`，不会随上游 `main` 分支变化。

也可以一次执行 `SETUP_ENV.ps1 -DownloadAssets`。如果没有 Windows 的 `py` 启动器，用 `-PythonExe "Python 3.11 的完整可执行文件路径"` 指定解释器。脚本不安装显卡驱动。

我们使用的官方代码版本是 `3ba69b41d070d7a56e79c287da5b24a7d90742aa`，由其 Git 记录固定子模块版本。仓库根目录的 `interactive_world_sim/` 是运行时下载的依赖，不混入我们的 Git 历史。安装器遇到已有但版本不符或被修改的官方源码会停止，保留原目录；不要用它重置自己的实验改动。

查看下载清单或只做校验：

```powershell
py -3.11 scripts\download_assets.py --list
py -3.11 scripts\setup_upstream.py --verify-only
py -3.11 scripts\download_assets.py --verify-only
```

这些工具只用 Python 标准库，不需要先安装推理依赖。下载器检查文件大小和哈希；已有文件不匹配时停止，不覆盖。中断下载保留 `.part`，再次运行会尝试续传；若服务器不支持续传或该文件校验失败，先检查或移走这个 `.part` 再重试。验证后的文件通过同目录硬链接发布，使用支持硬链接的本地文件系统，例如 NTFS。

## 操作窗口

双击 `START_PUSHT.cmd`。等待模型载入，点击窗口使其获得焦点，使用英文输入法：

- `W/A/S/D`：连续移动左臂。
- `I/J/K/L`：连续移动右臂。
- 点击窗口里的字母按钮：单步移动。
- `R` 或 **Start recording**：开始录制；再次按下会停止并保存。
- `Space` 或 **Reset**：重置当前场景，进行中的录像会先保存。
- `N` 或 **Next scene**：切换下一个初始场景，共五个；进行中的录像会先保存。
- `Escape` 或关闭窗口：保存并退出。

没有移动输入时，模型不推进。每次有效移动输入对应一次模型预测。操作时先录一段短片，再确认保存结果；发生的形状变化来自生成画面，不代表现实物体发生了材料形变。

双击入口将输出写入 `logs/pusht.log`。需要直接看到错误时，在 PowerShell 中运行：

```powershell
.\.venv\Scripts\python.exe -m local_runtime.play --episode 0
```

这种直接入口绕过了双击启动器的单实例锁；已有操作窗口打开时先关闭它。先用 `nvidia-smi` 查看 GPU 上的其他任务，再启动模型或批量采集。

## 保存的数据

每段轨迹写入新的 `recordings/<UTC时间戳_编号>/`：

- `trajectory.hdf5`：无损 128×128 RGB 图像、动作、按键和时间戳，是分析输入。
- `preview_10fps.mp4`：按 10 FPS 编码的观看预览。它没有保存真实操作的停顿长度。

HDF5 的对应关系为 `images[i] -- actions[i] --> images[i+1]`。执行 T 次动作，保存 T+1 张图像和 T 条动作。`observations/images` 包含录制开始时的画面；`actions` 是左右两臂的目标 XY 坐标，单位米，顺序为 `[left_x, left_y, right_x, right_y]`，不是按键位移。`normalized_actions` 保存模型输入，`keys` 的列顺序是 `wasdijkl`。

`observations/timestamp_unix`、`step_started_unix` 和 `step_finished_unix` 记录采集与推理的墙上时钟时间；`step_started_monotonic` 和 `step_finished_monotonic` 用于计算程序耗时。它们不能当作模拟物理时间或据此计算物体的真实速度。现有五帧运动评分使用五个连续观测的位置和角度，即四次相邻变化，没有用这些时间戳构造物理速度。

## 分析新录像

关闭或暂停操作后双击 `ANALYZE_LATEST.cmd`。它在 CPU 上分析 `recordings/` 中最新保存的一段，在新的 `analyses/` 子目录写出 `metrics.csv`、掩膜、模板、图表、叠加视频和网页。

也可以指定输入与一个尚不存在的输出目录：

```powershell
.\.venv\Scripts\python.exe -m shape_analysis.analyze recordings\某段录像\trajectory.hdf5 --output analyses\new_recording --open
```

默认用该录像第 0 帧拟合固定模板尺寸，需保证这一帧 T 清楚可见。跨录像比较时用 `--template` 指定同一个已保存的 `template.json`。绿色轮廓是颜色分割，黄色八点是固定 T 模板经平移、旋转拟合后的顶点。

这一步只提取形状和位姿。形状扣分与 GRU 运动评分由评分入口接着计算，见仓库首页的评分命令；不要把分析网页中的残差自动当作 GRU 分数。形状规则为有限残差严格大于 0.1 时扣 1 分。运动评分需要五个连续且通过位姿质量筛选的观测，接触或遮挡阶段可能缺失，缺失分数不表示正常。

## 适配范围

`local_runtime/pusht_runtime.py` 调用官方模型结构和权重，保留其图像裁剪、归一化与动作映射。适配层替换初始机械臂运动学的 Linux 依赖、兼容 checkpoint 中的路径元数据、关闭推理不使用的验证指标，并选择兼容 float32 的注意力后端。原官方源码和下载的模型配置不被改写。

官方项目及来源见仓库中的第三方说明；模型与初始数据的固定 URL、版本和哈希都在下载清单中。自动规划入口见 [MPPI 目标位姿规划](mppi.md)，其上下文动作读取方式与本页的手动操作入口分别说明。世界模型重训、VLM 微调和 RL 训练尚未实现。
