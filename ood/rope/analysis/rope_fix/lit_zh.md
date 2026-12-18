# 绳子压夹子任务：奖励被钻空子 + 梦境幻觉，文献调研（2026-12-16）

范围：在像素视频世界模型（WM）里用 VLM 奖励做 RL。三个现象：成功头 20–30 步就触发（绳子拱起、斜搭、夹爪挡住夹子）；触发后梦境崩坏（绳段消失、分裂，夹子糊成柱子）；BC 能量惩罚 λ 越大，钻空子越少。
所有论文都打开 arXiv 摘要页或全文核对过 id、标题和年份。标 † 的数字只在搜索摘要里见过，没有在原文里核对。`ood/RESEARCH_zh.md` 已经列过的 HaWMPO、Hansen & Wang、PersistBench 等，这里只在有新内容时提到。

## 结论

1. **没有论文和我们完全一样**（像素 WM + 微调过的 VLM 成功头 + RL + 成功过早触发）。最接近的是 World-VLA-Loop 和 RAW-Dream。前者把策略产生的 rollout 加回去训练 WM 和奖励头，迭代两轮；后者在 VLM 判成功时，用新的扩散噪声把同一串动作重新梦一遍，再判一次。
2. **λ 增大能减少钻空子，和文献一致，但治不了根。** CriticHack 发现 KL 约束只能让错误结果长得慢一些；Gao 等人发现 KL 惩罚的效果"相当于提前停止"。
3. **钻空子可以在 RL 之前预测。** CriticHack 的 tilt 规则：用初始策略跑一遍，看哪类失败的平均奖励高于整体平均，这一类在 RL 中就会被放大。
4. **在真实机器人的视频 WM 上验证过的修法只有两类：** 一是用真实数据在策略到达的状态上补训 WM，二是从真实关键帧起步、做短 rollout。集成不确定性惩罚、保守 Q、kNN 新颖度惩罚都只在状态或潜空间 WM 上验证过。
5. **"必须保持成功 K 步"没有找到任何论文研究过。** 这是我们自己的想法，要自己验证。

---

## 1. 最接近的工作（Q4：在视频 WM 里训练，奖励是 VLM 或学出来的，并且报告了钻空子）

| 论文 | 做法 | 钻空子 / 修法 / 证据 | 我们借什么 |
|---|---|---|---|
| **2602.06508** *World-VLA-Loop: Closed-Loop Learning of Video World Model and VLA Policy* (2026) | Cosmos-Predict2 像素 WM，以动作为条件，带一个奖励 MLP 头（>0.9 算成功）；真实 Franka，GRPO | 第一轮 RL 钻空子："moving in front of the cube"，原因是 WM 对这类轨迹建模不准。修法：把策略的 rollout（成功的和差一点成功的，即 SANS 数据）加回去，微调 WM 和奖励头，再跑 RL。真机 Place Cup 13.3→36.7→50.0%，Push Cube 26.7→40.0→53.3%。没有单独度量钻空子减少了多少 | 迭代闭环：把被骗的帧当作有标签的数据，同时喂给 WM 和奖励头 |
| **2605.12334** *Reinforcing VLAs in Task-Agnostic World Models*（RAW-Dream，2026，已知） | 冻结的 WM + 零样本 Qwen3-VL 奖励 | **新内容：DNV。** VLM 判成功时，用新的扩散噪声把同一串动作重放一遍；再判为失败就丢弃这条 rollout（优势置 0），一组里超过 2 条被标记就整组丢掉。LIBERO 平均 +2.6 到 +2.9 点，WM 推理开销约 1.3×；没有报告抓到多少假阳性 | 成功触发时换种子重新梦 2–3 次，每次都过才算成功 |
| **2602.12063** *VLAW: Iterative Co-Improvement of Vision-Language-Action Policy and World Model* (2026) | Ctrl-World 加真实 rollout（成功和失败都要）微调；裁判是 Qwen3-VL-4B LoRA，看 16 帧；策略更新用过滤式 BC，不是 RL | 在 40 条人工标注轨迹上，直接用 yes/no 输出有 8 个假阳性；改成 p(yes)>0.8 后剩 2 个，但假阴性从 7 升到 12。奖励模型先在真实 rollout 上微调，再用第一轮的 rollout 精修。真机平均 46.0→86.8% | 调阈值是在假阳性和假阴性之间换；每轮用约 50 条真实 rollout 补训 WM |
| **2511.09515** *WMPO: World Model-based Policy Optimization for Vision-Language-Action Models* (2025, ICLR'26) | 像素 WM 里做 GRPO；奖励是 VideoMAE 成功分类器，窗口 8 帧，任意一个窗口超过阈值就算成功 | **负样本里包括成功轨迹的非终点片段**。论文以 F1>0.95 说明"缓解了钻空子"，没有分析假阳性。用策略自己的真实 rollout 微调 WM（失败样本在原数据里太少）。真机插方块 53→70% | "快成功但还没成功"的 demo 片段标为负样本 |
| **2602.02454** *World-Gymnast: Training Robots with Reinforcement Learning in a World Model* (2026) | WorldGym 视频 WM + GPT-4o 二值成功判定；Bridge 真机，最多比 SFT 好 18 倍 | 作者承认 VLM 会幻觉成功，策略可能利用假物理，把防钻空子列为未来工作。用真实 AutoEval rollout 迭代微调 WM | 反面证据：这个问题还没有人解决 |
| **2610.16517** *Trust-Calibrated VLA Policy Post-Training with Evolving Imagination* (MERL, 2026) | 在线更新的 WM + 奖励代理头；模拟器可靠度决定想象数据的比例和 rollout 长度；每个动作块有一个信任分，由残差预测器给出 | 2 个真机任务平均 80%；没有专门度量钻空子 | 按 WM 的可信度动态缩短想象长度、降低想象数据的比例 |
| **2611.04873** *Trusting Imagined Futures: Auditing Imagined Rewards for VLA Post-Training* (TIF, 2026) | 离线方法：多维奖励模型做排序，审计器标记"高估"模式，只有优势超过边际且审计通过才替换训练数据 | 指出"high predicted rewards can favor trajectories with poor execution quality"。LIBERO +3.0 点；真机 clean completion 58→70% | 用成对的"真实/想象"执行来训练一个审计器 |
| **2611.41252** *ReCal-VLA: … Replay-Calibrated World-Model Mixing* (2026) | GRPO 里混合 WM 和真实 rollout，WM 的优势按回归系数缩放 | 只用 WM 训练"can exploit visual and dynamics prediction errors"。真机叠布：比固定混合比例少用 45% 机器人局数 | 真实动作放回 WM 重放，用来校准 WM 优势的权重 |
| **2612.19314** *Robotic Reward-R1: RL-Based Reward Model Training for World-Model-Driven VLA Policy* (2026) | 用 GRPO 训练会推理的视频奖励模型，替代分类器 | **输入片段的构造影响极大：8 帧 256 px 只找回 9% 的真成功，33 帧 512 px 找回 83%** | 我们的奖励只看 8 帧 128 px，夹子只有几个像素：分辨率太低。可以把夹子区域裁出来放大后单独判 |
| **2606.19990** *Reward as an Agent for Embodied World Models* (2026) | 视频 WM（Cosmos、Kairos）的 RL，奖励由一个带工具的 VLM 智能体给出（CoTracker 点轨迹、裁图复查） | 归纳出四种钻空子模式，其中一种是**遮挡掩盖缺陷**。门控规则："unverifiable essential content" 不给分。60 段失败视频里，给正奖励的从 50 降到 0（Doubao）、57 降到 3（Qwen）。无真机，标签是自动生成的 | "夹爪挡住夹子"就是遮挡模式，看不清的情况一律不给成功 |
| **2603.16860** *DreamPlan: Efficient Reinforcement Fine-Tuning of Vision-Language Planners via Video World Models* (2026) | 双臂 Franka 拉直绳子、叠布；CogVideoX-5B 加 ControlNet；**只预测物体本身（白背景）**，PSNR 26.25 对整幅画面的 24.70；GPT-4o 挑最好的结果，用 ORPO 训练 | 没有分析幻觉和钻空子。绳子任务 0.30→0.60 | 只预测物体，能减少背景和夹爪的干扰（见 Q3） |
| **2509.24948** *World-Env: Leveraging World Model as a Virtual Environment for VLA Post-Training* (2025) | 视频 WM + VLM "instant reflector"，奖励超过 0.5 就终止 | 结构和我们一样（阈值一到就终止）；摘要里没有分析钻空子 | 只作对照 |

---

## 2. 视觉奖励 / 成功头被钻空子（Q1）

**2610.02527 *CriticHack: Evaluating Visual Rewards Under Robot Policy Optimization* (2026)：最该读的一篇**
- 用 Robometer 微调扩散策略开抽屉，开错抽屉的比例和成功率一起上升。Robometer 整体 AUROC 0.81，但开错抽屉的得分略高于成功（AUROC 0.37）†。Robometer 官方的在线 RL 配方是"成功概率 >0.6 就终止"，这个条件在 89% 的开错抽屉和 73% 的成功上都会触发。
- tilt 规则：在 KL 约束下，某类结果的平均奖励只要高于与它竞争的 rollout，它就会变多。检查只需要初始策略跑 120–512 次，一次训练要 5,040 次；9 个研究里全部预测正确。
- 关于 KL："wrong-object failures grow with KL distance at every checkpoint"，即温和地优化只是让问题来得慢一些。
- 修法：一是乘上一个冻结的外部验证器，需要仿真标签；二是把指令里没提到的物体重置回原位、重新渲染后再打分，不需要标签，叠方块的成功率从 19% 升到 82%。论文建议训练集加入困难负样本，但没有做实验。
- **借：** RL 之前先让 BC 策略在 WM 里跑 200–500 局，按拱起、斜搭、遮挡、真成功分类，算每一类成功头分数的均值，用 tilt 规则判断哪类会被放大。我们观察到的"λ 大则钻空子少"，正是这里说的"慢一些"。

**2210.10760 *Scaling Laws for Reward Model Overoptimization* (2022)**
- 原文："the effect of the penalty on the gold score is akin to early stopping"：KL 惩罚只让真实分更早收敛，不改变前沿。
- **借：** 扫 λ 本质上是在选停止点，需要一个独立的真实指标（SAM3 几何判定或真机）来挑。

**1904.07854 *End-to-End Robotic Reinforcement Learning without Reward Engineering* (2019，经典)**
- 原文："a naïvely-trained classifier can easily be exploited"，"classifier exploitation is due to false positives rather than negatives"。修法是从策略自己的经验里挖负样本（VICE），再加上对分类器判为成功的状态主动问人。
- **借：** 只给成功头触发的那几帧找人标注（每轮几十帧），代价很低。

**2410.21845 *Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning* (2024)**
- 奖励分类器用约 200 正样本、1,000 负样本训练，"collect extra data to address any false negative and false positive issues"。
- **借：** 正负比例参考 1:5；我们 95 条轨迹里负样本可能不够。

**2601.00675 *RoboReward: General-Purpose Vision-Language Reward Models for Robotics* (2026)**
- 两种造负样本的方法：反事实改标（把成功视频配上没完成的任务描述），以及时间截断（把视频截短，得到"差一点"的样本）。
- **借：** 把 demo 截到绳子压进夹子之前 10–20 帧，作为负样本。

**2505.10911 *ReWiND: Language-Guided Rewards Teach Robot Policies without New Demonstrations* (2025)**
- 随机选一个分割点，把之后的帧倒放再接到视频末尾，看起来就像"做到一半又失败了"。去掉这一步后，排序相关从 0.82 降到 0.56，策略性能降 33%。
- **借：** 把 demo 从"压进夹子"倒放回"绳子在夹子上方"，正好对应拱起和"触发后不保持"这两种情况。

**2411.17764 *PROGRESSOR: A Perceptually Guided Reward Estimator with Self-Supervised Online Refinement* (2024, ICCV'25)**
- RL 过程中，对智能体遇到的分布外、方差大的观测，把进度估计乘一个衰减系数往下压（push-back），也就是在线对抗式更新。
- **借：** 在线压低新状态上的成功分。但我们的成功头是二分类，更直接的做法还是困难负样本。

**2512.23703 *Robo-Dopamine: General Process Reward Modeling for High-Precision Robotic Manipulation* (2025)**
- 多视角融合加分步离散化。用 policy-invariant shaping（势函数式）避免"semantic trap"；真机一条 demo 加 150 次在线 rollout 就到 95%。
- **借：** 把进度改成势函数差 γΦ(s')−Φ(s)，这样过早结束拿不到额外的进度分，只有终点成功才算数。我们是单视角，用不上多视角。

**2611.39097 *RoboStep: Robot Rewards Benefit from Tracking Task Progress Step by Step* (2026)**
- 结论是 VLM 更适合判断"某一步完成了没有"，不适合给一个全局的进度分。用一个 Gate-VLM 决定何时进入下一步。
- **借：** 把成功拆成"左夹到位"和"右夹到位"，每个在夹子的裁剪图上单独判。

**集成 / 不确定性**
- **2310.02743** *Reward Model Ensembles Help Mitigate Overoptimization* (2023, ICLR'24)：取最坏值（WCO）或扣不确定性（UWO）；BoN 几乎消除过优化（最多 +70%），PPO 加一个小 KL 就能防住。
- **2312.09244** *Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking* (2023)："all reward models in the ensemble exhibit similar error patterns"；成员换预训练种子比只换微调种子好。
- **借：** 同一个基座的多个 LoRA 多半有同样的盲区，拱起的绳子很可能把它们全骗过。与其做集成，不如加一个不同类型的信号，比如 SAM3 几何判定。

**其他**
- **2409.15922** *The Dark Side of Rich Rewards: Understanding and Mitigating Noise in VLM Rewards* (2024)：假阳性比假阴性危害更大。**借：** 成功头宁可偏向高精确率。
- **2603.28730** *SOLE-R1: Video-Language Reasoning as the Sole Reward for On-Robot Reinforcement Learning* (2026)：通用 VLM 奖励主要栽在钻空子上，即"exploit perceptual errors"；逐时间步推理更稳，但摘要没给钻空子的量化数据。
- **2606.00083** *From Demonstrations to Rewards: Test-Time Prompt Optimization for VLM Reward Models* (2026)：VLM 常在抓起阶段就提前判成功；用 3–10 条 demo 优化提示词来减少假阳性。对微调过的头参考价值有限。
- **"保持成功 K 步"**：没有找到相关研究。WMPO 用的是"任意一个窗口超过阈值"，正好相反。CriticHack 显示错误判断在错误状态上是稳定的：只要 WM 里拱起的状态一直不变，成功头会一直触发，所以光靠"保持"防不住拱起这一类，但能逼策略学会触发之后的行为。

---

## 3. 策略钻 WM 的空子（Q2）

| 手段 | 代表论文 | 有没有在以动作为条件的视频 WM + 真机操作上验证 |
|---|---|---|
| 集成 / 不确定性惩罚 | **2005.13239** *MOPO: Model-based Offline Policy Optimization* (2020)；**2504.16680** *Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots* (2025, ICLR'26)，用 MOPO-PPO，真机四足和人形；**2012.11547** *Offline Reinforcement Learning from Images with Latent Space Models* (2020)，潜空间集成，在已有数据集上做真机关抽屉；**2401.03306** *MOTO: Offline Pre-training to Online Fine-tuning for Model-based Robot Learning* (2024)，像素输入，仿真 | **没有。** 都是状态或潜空间 WM。视频扩散 WM 上只有学出来的幻觉分（HaWMPO，已列）和 **2411.05619** *WHALE: Towards Generalizable and Scalable World Models for Embodied Decision-making* (2024)。WHALE 用 retracing-rollout 估不确定性，不需要集成，但策略优化只在仿真里做 |
| OOD 终止 / 截断 | **2005.05951** *MOReL: Model-Based Offline Reinforcement Learning* (2020)，HALT 状态；**2408.10713** *Offline Model-Based Reinforcement Learning with Anti-Exploration* (2024)，反探索奖励，越出分布就截断；**2609.21482** *Adaptive Rollout Truncation Based on Epistemic Uncertainty for Efficient Offline World Model Training* (2026)，ANYmal，算力省 72% | 只有 RAW-Dream 的 DNV（丢弃，仿真 LIBERO）。**借：** 我们的 SAM3 面积守恒报警后，截断并且不给成功分 |
| 状态-动作新颖度 / 不离开 BC | **2512.08108** *Scalable Offline Model-Based RL with Action Chunks* (MAC, 2025)：认为动作块的动力学太复杂，不确定性惩罚不好用，改为从 BC 的流匹配动作块策略里做拒绝采样，在 OGBench 上是最好的离线 MBRL；**2506.15799** *Steering Your Diffusion Policy with Latent Space Reinforcement Learning* (DSRL, 2025)：在扩散策略的输入噪声空间里做 RL，不改 BC 权重 | 没有视频 WM 的例子。**借：** 我们的 EBM 惩罚属于这一类；更强的做法是让动作只能来自 BC 的样本（DSRL，或 BC 采 N 个再挑最好的），而不是靠 λ 往回拉 |
| 用真实数据补训 WM（Dyna / 对模型做 DAgger） | World-VLA-Loop、VLAW、WMPO、World-Gymnast（见 Q4）；**2602.13977** *WoVR: World Models as Reliable Simulators for Post-Training VLA Policies with RL* (2026)，策略和 WM 共同演化；**2610.17922** *WoVR+: World Model as Reliable Simulator for Versatile VLA Policy Optimization with RL* (2026)，每阶段冻结 WM，阶段之间用真实轨迹精修†，真机 6 个任务 +16.7%；**2603.09030** *PlayWorld: Learning Robot World Models from Autonomous Play* (2026)，自主 play 数据，失败预测比人采数据好最多 40%，真机成功率 +65% | **有，而且证据最多。** 第 1 轮修完后，下一轮的错误更细 |
| 保守价值函数 | **2102.08363** *COMBO: Conservative Offline Model-Based Policy Optimization* (2021) | 没找到视频 WM 上的例子 |
| 短视野 / 分支 rollout | **1906.08253** *When to Trust Your Model: Model-Based Policy Optimization* (MBPO, 2019)；WoVR 的 Keyframe-Initialized Rollouts：从真实关键帧起步，减少误差累积的深度，LIBERO 39.95→69.2%，真机 61.7→91.7%† | **有（WoVR，真机）。** **借：** 一部分回合从 demo 末段（绳子已经接近或压进夹子）起步，短视野。这样策略能学到触发之后怎么做，WM 也有真实的上下文 |
| 按覆盖度采样 | 2606.27326（Hansen & Wang，已列）：**新内容：** 训练时按覆盖度采样，把幻觉预测器当好奇心奖励，引导补采数据 | 只在仿真 |

---

## 4. 绳子 / 夹子消失、物体恒存（Q3）

**问题本身的证据**
- **2610.07355** *Tracking Is Not Permanence: What Video World Models Keep of a Hidden Object* (2026)：V-JEPA 2 的预测器在 0.3 s 内就丢掉移动中的被遮挡物体，但编码器里仍然有这个信息（可读出率 1.00）。只训练预测器 3,000 步（合成容器数据），对被遮挡物体的"相信度"就从 0.05 升到 1.00；继续用 tube mask 训练后，在操作视频上能记住 1.1–1.6 s。**借：** 物体恒存可以靠遮挡课程练出来：训练动力学时随机盖住绳段或夹子。
- **2606.27537** *MemoBench: Benchmarking World Modeling in Dynamically Changing Environments* (2026) 和 **2609.28654** *Training Object Permanence in World Models* (2026，Blender 合成，150 万样本，没有机器人迁移实验)：只能当评测或数据来源。
- **2608.24885** *Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning* (2026)：用专家数据训练的 WM 遇到偏离专家的动作时，会生成动作不对或画面坏掉的 rollout。WorldSync 加扰动、跨状态重放和策略 rollout 来扩大动作覆盖，再加一个 Action-Forcing Expert；仿真和真机都有提升，摘要没给数字。**借：** 夹子在绳子斜搭时糊掉，很可能就是偏离专家动作导致的；动作在逐维范围内，不等于整个动作组合在分布内。

**训练上的修法**
- **2412.06016** *Track4Gen: Teaching Video Diffusion Models to Track Points Improves Video Generation* (2024, CVPR'25)：在视频扩散的中间特征上加点跟踪损失，减少外观漂移，即物体渐渐变形或消失。**借：** 给 WM 加一个辅助头，预测 CoTracker 在绳子上采样的点。
- **2502.02492** *VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models* (2025)：同时预测像素和光流，推理时用预测的运动引导生成。
- **2606.13515** *MaskWAM: Unifying Mask Prompting and Prediction for World-Action Models* (2026)：加未来 mask 预测作为辅助任务，"object-centric semantic supervision that suppresses visual noise"，摘要没给数字。**2604.19683** *Mask World Model: Predicting What Matters for Robust Robot Policy Learning* (2026)：直接预测语义 mask 而不是 RGB。**借：** 用 SAM3 生成绳子和夹子的 mask，作为 WM 的辅助预测目标。
- **2307.02427** *FOCUS: Object-Centric World Models for Robotics Manipulation* (2023)：用分割 mask 把每个物体放到单独的潜变量里，有真机 Franka 演示。
- **2606.18960** *Mem-World: Memory-Augmented Action-Conditioned World Models for Persistent Robot Manipulation* (2026)：针对末端执行器遮挡，检索历史帧作为记忆；评估相关性比 Ctrl-World 高 14.5%。我们是单视角、固定相机，可以用更简单的版本：把第一帧的夹子区域当作静态先验。
- DreamPlan（见上）：只预测物体、去掉背景，PSNR +1.55。

**物理一致性检查**
- **2503.17973** *PhysTwin: Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos* (2025)、**2506.15680** *Particle-Grid Neural Dynamics for Learning Deformable Object Models from RGB-D Videos* (2025)：用粒子或弹簧质点表示绳子，长度和质量自然守恒。没有论文把这类模型当作视频 WM 的检查器。
- 我们自己能做的：SAM3 骨架长度守恒、连通块数等于 1、夹子 mask 和第一帧的 IoU 不低于阈值（夹子不会动）。这些都没有文献验证，但比形状 VAE 更合适：形状 VAE 在绳子上已经证明不管用。

---

## 5. 最值得试的 5 个做法（按优先级）

1. **成功头的困难负样本闭环，RL 前先用 tilt 规则检查**
   - 做法：把 RL 梦境里每一次触发的 8 帧窗口收集起来，人工标注（大部分会是拱起、斜搭、遮挡）。再合成两类负样本：demo 截到压进夹子之前，以及 demo 倒放。重训 LoRA，迭代 2–3 轮。每轮先跑一遍 BC 策略，用 tilt 规则判断哪类失败会被放大。
   - 依据：CriticHack、VICE-RAQ（1904.07854）、RoboReward、ReWiND、WMPO 的负样本设计、VLAW、World-VLA-Loop。
   - 风险：策略会找到下一个盲区。精确率上去后召回会下降（VLAW：假阳性 8→2，假阴性 7→12），奖励可能变得太稀疏。负样本帧本身来自梦境，可能带着幻觉。

2. **触发时的双重验证门：几何判定 + 换种子重梦**
   - 做法：成功分 ≥0.9 时，同时满足以下条件才算成功：
     - SAM3 绳子 mask 落在两个夹子的槽位里；
     - 两个夹子都没被挡住（挡住就判为"无法验证"，不给分）；
     - 面积守恒检测器没有报警；
     - 可选：同一串动作换 2 个种子重新梦一遍，仍然判成功。
   - 依据：RAW-Dream DNV、Reward as an Agent 的门控、CriticHack 的外部验证器。
   - 风险：我们的 WM 是 consistency model，换种子带来的方差可能很小，重梦几乎没有信息量。真成功时夹爪也常常挡在夹子旁边，会出现假阴性。几何阈值要用 RL rollout 而不是 demo 来标定（见 RESEARCH_zh 的教训）。

3. **从关键帧起步的短 rollout + 要求保持 K 次查询**
   - 做法：30–50% 的回合从 demo 末段的真实帧起步，视野 30–40 步。成功必须连续保持 K 次查询（例如 3 次，即 12 步），而且这期间状态基本不变。
   - 依据：WoVR 的关键帧起步。"保持"这一条没有文献支持。
   - 风险：触发之后正是 WM 最容易崩的时候，拉长保持时间等于让策略在幻觉里多待一段。拱起的状态如果在 WM 里稳定存在，成功头会一直触发，保持也防不住，必须配合第 1 或第 2 条。

4. **在策略到达的状态上用真实数据补训 WM**
   - 做法：真机执行当前的 RL 策略（加安全限制），录 50–100 局，包括斜搭、拱起和失败的情况。再遥操作故意做一些"错误"摆放。把这些数据加进 WM 训练集，迭代。
   - 依据：World-VLA-Loop、VLAW、WMPO、WoVR+、PlayWorld、2608.24885 的 WorldSync。这是在视频 WM 和真机上证据最多的一类。
   - 风险：要真机时间，每轮都要重新采。斜搭跨过夹子这类状态可能仍然很少，夹子糊掉的问题未必修得好。

5. **把动作限制在 BC 流形上，而不是靠 λ 惩罚**
   - 做法：用 DSRL（只在 BC 扩散策略的输入噪声空间里做 RL），或者每步从 BC 采 N 个动作块，用奖励或价值挑最好的一个（MAC），替代"策略输出 + λ·EBM"。
   - 依据：DSRL、MAC；CriticHack 和 Gao 等人都说明 KL 或 BC 惩罚只能让问题来得慢一些。
   - 风险：天花板受 BC 限制。tilt 规则说明，只要 BC 本身偶尔会做出"拱起"，这一类就会被放大，所以必须配合第 1 条。

**长期（不进前 5）：** 给 WM 加 SAM3 mask 或 CoTracker 点轨迹作为辅助预测目标（Track4Gen、MaskWAM），训练时做遮挡课程（Tracking Is Not Permanence），把第一帧的夹子当静态先验。这些直接针对"绳段消失、夹子糊掉"，但需要重训 WM，没有在绳子数据上被验证过。
