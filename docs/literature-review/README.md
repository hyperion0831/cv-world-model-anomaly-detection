# Reading notes: reducing physical errors in robot world models and generated video

[Download the reading notes (PDF)](reading-notes.pdf)

**What helps a video model keep an object intact and move it plausibly?** During training, give the model something concrete to predict alongside image pixels, such as depth or the path of a point on an object. During generation, give it a motion path from a simulator. With a frozen generator, sample several futures for the same input and use a separate measurement to choose one. With access to the weights, preference training can teach the generator to produce the better of two outcomes more often.

**Read these three first.** *PIN-WM* is a close match for rigid T pushing because it measures the error in the rotation after a push. *WMReward* is useful for a frozen generator because it compares different ways to choose among the same number of candidate futures. *RigidBench* found that fine-tuning improved trajectory accuracy while whole-frame image similarity barely moved.

The 29 studies below measure physics in different ways. Some compare predicted motion with a filmed event, others ask people to judge a clip, and others measure the error in a rigid object's trajectory. The numerical comparisons come from the individual studies (reviewed November 17, 2026).

## When you can train the predictor

- **Remember what was visible before occlusion.** A gripper passing over an object can make the object disappear from the prediction. Ebert et al. let the predictor copy pixels from an earlier image. In real-robot pushes around an obstacle, the moved object made 10.6 pixels of progress toward its goal on unseen objects, versus 0.83 for the model without those skip connections. F. Ebert et al. [Self-Supervised Visual Planning with Temporal Skip Connections](https://proceedings.mlr.press/v78/frederik-ebert17a.html). CoRL, 2017, Table 2.

- **IWS.** Interactive World Simulator adds noise to the encoded observation history during training so it can continue from an imperfect prediction. The authors demonstrate interactive rollouts longer than ten minutes. Y. Wang et al. [Interactive World Simulator for Robot Policy Training and Evaluation](https://www.roboticsproceedings.org/rss22/p018.html). RSS, 2026, Training method and long-horizon results.

- **RoboScape.** Train the robot video predictor to estimate depth and track keypoints alongside RGB. With keypoint supervision fixed, adding depth supervision reduced mean absolute relative depth error from 0.408 to 0.378 over five runs. Adding keypoints with depth already present improved the paper’s action-sensitivity measure from 2.953 to 3.442. Y. Shang et al. [RoboScape: Physics-informed Embodied World Model](https://papers.neurips.cc/paper_files/paper/2025/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf). NeurIPS, 2025, Table 2.

- **MMPhysVideo.** A teacher learns masks, geometry and tracked 3D points alongside video. A student learns to generate RGB alone. On CogVideoX-5B, the automated VideoPhy physical-commonsense score rose from 32.3 to 44.2 overall and from 19.6 to 32.2 for solid–solid interactions. S. Lin et al. [MMPhysVideo: Physically Plausible Video Generation Through Joint RGB-Perception Modeling](https://arxiv.org/html/2604.02817v2). arXiv, 2026, Table 1.

- **WorldSync.** Vary the robot commands during training and supervise how the arm moves in response. On ten RoboTwin tasks, with training data and step count fixed, the two action-grounding objectives together reduced raw end-effector trajectory error from 0.0204 to 0.0138. S. Chen et al. [Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](https://arxiv.org/html/2608.24885v2). arXiv, 2026, Table 2.

- **Robot-Factored World Models.** Render where the controller expects the robot to move, then let the generator predict the surrounding scene. On DROID, switching from a mesh driven by raw commands to one driven by controller-predicted motion lowered perceptual image distance from 0.187 to 0.179. Figure 4 shows why adding depth can help distinguish overlap in the camera image from contact. B. Kim et al. [Robot-Factored World Models via Robot Rendering](https://arxiv.org/html/2607.22535v2). CoRL, 2026, Table 3 and Figure 4.

- **Hybrid Particle-Voxel Dynamics.** Encode RGB-D observations in a 3D grid, predict its change under the action, then render the decoded particles. Across six ALOHA tasks including T pushing, relative depth error averaged over 200 steps was 0.097, versus 0.163 for IWS in the authors’ evaluation. J. Wang et al. [Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation](https://arxiv.org/abs/2611.04492). arXiv, 2026, Table 1.

## When you can specify geometry, material or force

- **PIN-WM.** Fit physical parameters such as friction from videos and simulate a push using the known rigid object geometry. For a single simulated push with matched actions, the orientation error was 0.13 radians, versus 0.40 for ASID. The robot pushing a T on slippery glass is a separate real-world demonstration. W. Li et al. [PIN-WM: Learning Physics-INformed World Models for Non-Prehensile Manipulation](https://www.roboticsproceedings.org/rss21/p153.html). RSS, 2025, Table II and Appendix C.

- **PhysGen.** Segment objects in a photograph, move them with a 2D rigid-body simulator under force or torque, and use diffusion to refine the frames. Against 50 real videos of one scene, Motion-FID was 30.20, versus 38.76 for SEINE (lower is better). S. Liu et al. [PhysGen: Rigid-Body Physics-Grounded Image-to-Video Generation](https://arxiv.org/html/2409.18964v1). ECCV, 2024, Table 2.

- **Physical Simulator In-the-Loop.** Reconstruct an initial generated video as a 3D scene, simulate its motion, then regenerate using the corrected trajectories. Mean mask overlap with the simulated target was 0.84, versus 0.75 for SG-I2V with simulator guidance. L. G. Foo et al. [Physical Simulator In-the-Loop Video Generation](https://arxiv.org/html/2603.06408). CVPR, 2026, Table 1.

- **PhysCtrl.** Train on 550,000 simulated animations of rigid objects, elastic objects, sand and plasticine. The model predicts 3D point trajectories from the material and force, then uses those paths to guide the video. C. Wang et al. [PhysCtrl: Generative Physics for Controllable and Physics-Grounded Video Generation](https://arxiv.org/html/2509.20358v1). NeurIPS, 2025, Method and training data.

- **PhyCo.** Use simulation to teach a video generator how an object responds to a specified force. In a test on 25 real-world videos, the angle between the requested and observed directions of travel averaged 15.2°, versus 40.5° for Force-Prompting. A sliding block can change travel direction without rotating. S. Narayanan et al. [PhyCo: Learning Controllable Physical Priors for Generative Motion](https://arxiv.org/html/2604.28169). CVPR, 2026, Force Direction Adherence.

## When the generator is already trained

- **WMReward.** Predict the future in V-JEPA 2 feature space and pick the candidate whose features best match that prediction. On the original Physics-IQ continuation task, MAGI-1 scored 55.22 with ordinary sampling, 60.34 with WMReward picking one of 16 samples, and 54.71 with Qwen2.5-VL picking one of 16. J. Yuan et al. [Inference-time Physics Alignment of Video Generative Models with Latent World Models](https://arxiv.org/html/2601.10553v2). CVPR, 2026, Table 1.

- **Proprio.** The generator supplies its own score through denoising errors around moving regions. On TurboWan2.2, selecting among eight candidates and refining with the motion score raised original Physics-IQ from 32.2 to 37.5. M. Hassan et al. [Proprio: Latent Self-Scoring and Inference-Time Refinement for Physically Plausible Video Generation](https://arxiv.org/html/2605.28230v1). arXiv, 2026, Table 3.

- **PhyT2V.** Caption a first attempt, identify what went wrong in the event, revise the text prompt and regenerate. On VideoPhy prompts with CogVideoX-5B, the automated physical-commonsense score rose from 0.26 in round one to 0.42 in round four. The evaluator used for feedback also contributes to the reported assessment. Q. Xue et al. [PhyT2V: LLM-Guided Iterative Self-Refinement for Physics-Grounded Text-to-Video Generation](https://arxiv.org/html/2412.00596). CVPR, 2025, Table 1.

## When you can fine-tune on pairs of better and worse videos

- **ABot-PhysWorld.** Generate clips for the same initial image and instruction. A visual judge checks contact, penetration and other events, and the generator trains on preferred and rejected clips. On 174 text-conditioned manipulation videos with 886 questions, the composite robot-domain score rose from 0.8785 to 0.9306 after preference training. Y. Chen et al. [ABot-PhysWorld: Interactive World Foundation Model for Robotic Manipulation with Physics Alignment](https://arxiv.org/html/2603.23376v2). arXiv, 2026, Table 1, PBench.

- **RDPO.** Use partial reconstruction from a real video to build the preferred example and ordinary generation to supply the other example. On LTX-Video 2B, Physics-IQ was 24.40 for the base model, 24.71 with preference training alone and 25.21 when combined with supervised fine-tuning. W. Qian et al. [RDPO: Real Data Preference Optimization for Physics Consistency Video Generation](https://arxiv.org/html/2506.18655v1). arXiv, 2025, Table 1.

## How to tell which physical errors improved

- **RigidBench.** Compare generated rigid objects with simulator ground truth for motion, geometry and identity. On Wan 2.2 TI2V-5B, the selected fine-tuned checkpoint reduced 3D trajectory error by about one fifth while whole-frame SSIM changed little. S. Jain and S. Wu. [RigidBench: Evaluating Rigid-Body Physics in Video Generation Models](https://arxiv.org/html/2608.15555v1). arXiv, 2026, Sections 4 and 5.1.

- **Physics-IQ.** Continue a video of a real physical experiment and compare predicted motion with the filmed outcome. The original dataset contains 66 setups recorded from three views in two takes, giving 396 clips. This is the benchmark version used in the WMReward and Proprio comparisons above. S. Motamed et al. [Do generative video models understand physical principles?](https://arxiv.org/html/2501.09038v3). WACV, 2026, Original protocol.

- **Physics-IQ Verified.** An audit revised prompts, references and aggregation in the original benchmark. Across six image-to-video models, ranking agreement between the two protocols was Kendall’s tau = 0.46. T. Rädsch et al. [Physics-IQ Verified](https://arxiv.org/abs/2606.18943). arXiv, 2026, Six-model comparison.

- **VideoPhy.** Human raters assess whether a generated event follows the caption and whether it makes physical sense. CogVideoX-5B satisfied both criteria in 39.6% of instances in the authors’ evaluation. This joint human rate differs from the automated physical-only score used in some later papers. H. Bansal et al. [VideoPhy: Evaluating Physical Commonsense for Video Generation](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fce2d8a485746f76aac7b5650db2679d-Abstract-Conference.html). ICLR, 2025, Human evaluation.

- **PhyGenBench.** Use 160 prompts covering 27 physical laws. The evaluator examines the key event, its timing and the full clip. The event order matters when one frame can look right even though the outcome happened before its cause. F. Meng et al. [Towards World Simulator: Crafting Physical Commonsense-Based Benchmark for Video Generation](https://proceedings.mlr.press/v267/meng25c.html). ICML, 2025, Benchmark and evaluator.

- **MiraBench.** From the same starting scene, change the command so the action should fail, such as releasing a grasp too early. Check whether the model still shows success. Its human-annotation corpus contains 906 generated videos. T. Yang et al. [MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models](https://arxiv.org/html/2605.29360v1). arXiv, 2026, Section 5.

- **WorldOracle.** Compare a predicted rollout with a real robot execution from the same initial observation and low-level actions. The benchmark checks physical state changes and the location and appearance of the interaction. It includes both successful and failed executions. H. Duan et al. [WorldOracle: Benchmarking Action-Conditioned World Models against Real-World Executions](https://arxiv.org/html/2610.18826v5). arXiv, 2026, Section 3.

- **World Models’ Last Exam in Physics.** First check whether the physical event is visible enough to measure. Then apply a task-specific measurement. On 160 video pairs, the resulting ranking agreed with the human majority on 85 pairs, versus 73 for a direct vision-language judgment. M. Gao et al. [World Models' Last Exam in Physics](https://arxiv.org/html/2610.08791v1). arXiv, 2026, Section 3.3 and Figure 4.

- **RoboGaze.** Locate visible faults in time and rank generated demonstrations. Across 40 conditions with six candidates each, human raters judged 80% of the half retained by RoboGaze usable, versus 71% for GLiDE+. M.-L. Nguyen et al. [RoboGaze: Evaluating Robot World Models via Structured Vision-Language Analysis](https://arxiv.org/html/2606.28385v2). arXiv, 2026, Section 3 and Table 24.

- **RoboWorM.** Recover the robot’s 3D joint trajectories and check quantities such as rigid-link lengths and changes in acceleration. For a manipulation video, an analogous question is whether the *pushed object* keeps its shape. D. Le Thien et al. [RoboWorM: Evaluating Movement Realism, Consistency and Acceleration Affects in Embodied Video World Models](https://arxiv.org/html/2610.33807v1). arXiv, 2026, Sections 3–4.

## Two related studies that help interpret the results

- **What does more training data fix?** Kang et al. use simulated 2D collisions to separate familiar conditions, new combinations of familiar events, and values outside the training range. Scaling improved some kinds of generalization, while the models still struggled to extrapolate the dynamics outside that range. B. Kang et al. [How Far Is Video Generation from World Model: A Physical Law Perspective](https://proceedings.mlr.press/v267/kang25g.html). ICML, 2025, Controlled generalization experiments.

- **How much spatial detail helps a planner?** DINO-WM predicts spatial image features after an action. On 50 PushT start–goal pairs, the planner reached the goal in 90% of cases with a grid of patch features, versus 44% with one global CLS token from the same encoder. G. Zhou et al. [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://proceedings.mlr.press/v267/zhou25t.html). ICML, 2025, Table 2.
