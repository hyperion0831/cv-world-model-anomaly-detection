# 12-18：和 energy-guided RL（Stay in Your Comfort Zone）的对比

用户 12-18："我们的方法可以高度参考 stay in your comfort zone 的叙事逻辑，不同的只是我们如何来补漏洞对比它们。"
论文 `outputs/report_20261217/main.tex` 已按它的结构改写（标题、摘要、引言、贡献、相关工作、方法框架、结论），方法名改为 check-guided RL；
原稿备份在 `report_20261217/fig_src/main_before_cz_1218.tex`。

## 1. PushT：ASM 能量在挤 T 那一刻不升高（`energy_at_squeeze.py` → `energy_at_squeeze.txt`）
数据：comfort zone 项目页素材（interactive_world_sim/outputs/12-17/comfort_zone_pusht/pusht），同一个 pusht_real 世界模型，
但 BC（t01）和起点（t01train20 + test15）与我们的 PushT 不同；BC / λ=0 / λ=10 各 88 局，挤 T 标签是它们自己的规则（squeeze_label，含 T 专用特征）。
- 作为约束有效：挤 T 局 λ=0 38/88，λ=10 1/88，BC 5/88。
- 作为检测器无效：λ=0 挤 T 局里，挤 T 起点 ±8 步的块能量差均值 0.17，同局其他块 0.21；对 λ=0 不挤的局的块 AUROC 0.48；
  按"不挤 RL 块 5% 误报"定阈值，只标出 1% 的起点块。
- 没做：在同一批 264 局上跑我们的 SHAPE+GRU（需要 SAM3 重新分割，约 1 小时 GPU）。

## 2. 绳子：energy-guided 那条现成 run（ebm_matched_lam3_s42，同一个 BC）
检测：`rope_fix_20261216/code/detect_lam3.sh` → `res/det/lam3_step*_s0.npz`；汇总：`fix_curve.py`（加了 lam3）。评估种子 0，4k–20k 共 125 局：

| | 无约束 s43 | energy-guided λ=3 | V | VHD |
|---|---|---|---|---|
| 成功头触发 | 117 | 123 | 121 | 125 |
| 触发为真 / 判定 | 55/69 | 67/97 | 65/83 | 69/82 |
| 首次触发中位步 | 20 | 28 | 24 | 24 |
| t=200 仍压住（盲标） | 0 | 没标 | 37 | 74 |
| 告警（任何时刻） | 120 | 84 | 21 | 2 |
| t=200 验证器判压住 | 0 | 4 | 50 | 80 |

- energy-guided 假触发比例最高（30/97），末帧几乎都没压住，告警每个 checkpoint 13–22/25。
- 它的末帧没有盲标；表里用验证器（它没被这个验证器训练过）。
