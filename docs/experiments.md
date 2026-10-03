# 实验源码与运行范围

主要可运行流程是 `scripts/scoring.py`、手动操作与录制，以及三组脚本采集器。算法文件从已有项目复制，计算方法和冻结结果不变；新增脚本处理相对路径、固定依赖下载和新输出目录。

- `scripted_rollouts`：短按键序列采集与分析。
- `stress_rollouts`：双臂向内、保持等压力序列采集与分析。
- `long_horizon`：较长的生成序列。
- `temporal_scorer`：真实录像 CV 状态提取、五帧样本、GRU、训练、运动突跳 baseline、生成录像评分。
- `synthetic_discrimination`、`flexible_template_ablation`：人工生成的掩膜变化与模板对照。
- `occlusion_diagnostics`、`parametric_diagnostics`、`plane_rectification`：遮挡、几何参数与平面校正诊断。
- `real_vs_reconstruction`、`recorded_action_replay`、`native_shape_benchmark`：真实画面、模型重建或动作重放等早期比较。

这些目录保留已完成的源码及计划/策略配置，不表示每项探索都支持当前结论。旧脚本中固定的历史运行路径对应当时实验；完整历史录像、逐帧图像和内部来源记录未全部放入 GitHub。重新执行旧诊断，需要先生成或提供它要求的输入，不能把缺少历史输入解释为已经重现该实验。

`shape_analysis/review.py` 和 `manual_masks.py` 及其 HTML 模板是早期开发的复核工具，保留源码，当前没有用它们产生训练或测试人工标签。

`tools/` 保留报告、视频、数据导出与检查代码。其中 `build_progress_package.py`、`build_shape_penalty_video.py` 使用当时完整的运行目录、已保存的分析 PNG、FFmpeg 和 Windows 中文字体；首次克隆后的常规入口是 README 中的 `scripts/`。`build_progress_showcase_20260922.py` 是早期展示构建器，已经被当前进展包替代。旧打包器生成的额外材料不属于当前分享内容。

## 已包含的原始输入

- `examples/left_push.hdf5`：当前接触演示的全部 91 帧。
- `examples/shape_change.hdf5`：形状变化演示来源的全部 401 帧；现成视频只展示其中连续 0–170 帧。
- `config/official_sources.json`：15 段真实录像的固定地址、版本和 SHA256，原录像约 2.43 GB，未提交。
- `research/references/DOWNLOAD_MANIFEST.json`：官方世界模型与五个初始化场景的固定下载计划。

示例录像全部来自世界模型生成，并非物理机器人的实拍。原始 HDF5 保留观测和动作，固定 10 fps 视频用于观看；推理墙钟耗时不是物理时间。

仓库整理没有重新训练 GRU，也没有改变负样本幅度、阈值或质量筛选。原先分享的 ZIP 保持原样。
