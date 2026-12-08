# 真机 PushT rollout（BC / DICE-RL）

环境设置、ROS 启动和休眠的步骤与 [REAL_ALOHA.md](REAL_ALOHA.md) 相同。不同之处：rollout 只驱动 puppet，不需要 master，也没有启动手势。

## 0. 准备（只做一次）

rollout 包（2026-11-06 版）放在 Backup 硬盘上，仓库根目录的 `rollout` 是指向它的软链接，脚本默认读取 `rollout/pusht`：

```bash
ln -sfn /media/yiruwu/Backup/rollout rollout
echo '/rollout' >> .git/info/exclude        # 软链接不会被 .gitignore 里的 rollout/ 匹配，这样 git status 里不会出现
```

- 硬盘必须挂载在 `/media/yiruwu/Backup`，否则脚本会报找不到文件。
- 任务、起点、BC 和 RL 存档的说明见 `rollout/pusht/TASK.md`。
- 旧的包在 `/media/yiruwu/Backup/rollout_old`，新代码不再读它。

**自检（不连机器人）：**

```bash
PYTHONPATH=$PWD/scripts/data_collection python rollout/check_package.py --ckpt rollout/pusht/rl/on/model_step_40000.pth
```

- 要加 `PYTHONPATH`：`check_package.py` 用 `resolve()` 找仓库，会顺着软链接跑到 `/media/yiruwu/Backup`，找不到脚本。
- 正常输出是所有文件 `[ok]`，最后一行 `ALL OK`。
- `--all` 检查包里全部 40 个 RL 存档。

## 1. 启动 ROS（终端 A）

```bash
roslaunch aloha 4arms_teleop.launch
```

## 2. 运行（终端 B）

```bash
pkill -f collect_real_aloha        # 清掉残留的采集进程（它会占用相机）

# 1) 裸 BC（rollout/pusht/bc.pt，所有 RL 存档的底座）
python scripts/data_collection/pusht_bc_policy_aloha.py

# 2)-4) RL on：40k、38k、36k
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt rollout/pusht/rl/on/model_step_40000.pth
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt rollout/pusht/rl/on/model_step_38000.pth
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt rollout/pusht/rl/on/model_step_36000.pth

# 5) RL off：40k。要小心，手放在停止踏板上
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt rollout/pusht/rl/off/model_step_40000.pth
```

- **顺序：** 先跑裸 BC 看成功率，再跑 RL。如果连着几个成功率都很低，把 `data/real_rl_runs/`（和 `data/real_bc_runs/`）整个 zip 上传到 Yiru 的 Google Drive。
- **起点 / 难度：** 不加参数就是 easy（`rollout/pusht/starts.json` 里的 20 个）。加 `--difficulty medium` 或 `--difficulty hard` 换难度，见下面"调整难度"一节。
- **存档：** `rollout/pusht/rl/{on,off}/model_step_<N>.pth`，N = 2000、4000……40000。换存档就是换 `--ckpt`。
- **不属于这个 BC 的存档会被拒绝：** 存档里冻结的 BC 必须和 `rollout/pusht/bc.pt` 逐位相同，目标和动作单位文件也要一致，否则脚本直接退出。旧包（`rollout_old`）里的存档都会被拒绝。
- **BC 脚本和 RL 的底座是同一个 BC。** 也可以用 `--strategy base` 跑某个 RL 存档里冻结的 BC，结果应该和裸 BC 一样。
- **实时分块（RTC）默认开启：** chunk 仍然是 4 步，但每 2 步就重新查询一次策略，重叠的那一步把新旧两个 chunk 各取 50% 混合，chunk 之间不再跳变。
  - `--rtc-mode new`：重叠步只用新 chunk。
  - `--rtc-blend 0.7`：blend 模式下新 chunk 的权重。
  - `--rtc-exec 0`：关闭 RTC，回到原来"4 步全执行完再查询"的方式（之前所有真机结果都是这样跑的）。
  - 启动时打印 `[exec] ...`，显示当前用的是哪种方式。
- **推理延迟自动测量：** 启动时预热后计时 20 次，打印 `[latency] policy call ... mean, ... p95`；p95 超过 60 ms（10 Hz 周期的 60%）会警告。每回合在 `episodes.jsonl` 里记 `infer_bench`、`infer_ms_mean/p95/max`、`busy_ms_mean/max` 和 `overrun_cycles`（超过 100 ms、指令发晚了的周期数）；每步的 `infer_ms`、`busy_ms` 存在 `policy_log/episode_N.npz`。
- **关节电流（力矩的近似）：** 窗口里显示每条臂的最大电流（mA）。每回合在 `episodes.jsonl` 里记 `effort_abs_max`、`effort_abs_mean`、`effort_arm_abs_max`，每步存在 npz 的 `effort` 里，hdf5 里是 `obs/joint_effort`。
- 启动时会打印 `ms/chunk`，应该远小于 100 ms（实测 15–25 ms）。如果接近 100 ms，加 `--num-samples 8`。
- **回合长度上限：** 默认 400 步（10 Hz，40 秒），和 WM 评估一致。用 `--cap` 修改，两个脚本都支持，例如 `--cap 500`。默认值定义在 `pusht_bc_policy_aloha.py` 的 `CAP`，RL 脚本也从这里导入。
  - 用 500 步跑出来的成功数不能直接和 `rollout/pusht/TASK.md` 里的世界模型成绩比，因为 WM 是按 400 步算的。BC 对照组也要用同样的 `--cap`。
  - 建议用 `-o` 单独存放。事后可以用 `episodes.jsonl` 里的 `first_success_step` 算出 400 步以内的成功数，和 WM 对比（`0 < first_success_step <= 400`）。

## 调整难度（起点范围，2026-11-08 起，BC 和 RL 脚本都有）

难度只改"T 初始位置的随机化范围"，目标、成功判据、策略都不变。起点中心都是 (60, 71) 像素、−155°（128×128 的策略画面里）。

| `--difficulty` | 范围 | 起点个数 | 起点文件（`rollout/pusht/`） |
|---|---|---|---|
| `easy`（不加参数就是它） | ±5 像素，±15° | 20 | `starts.json` |
| `medium` | ±5 像素，±30° | 20 | `starts_medium.json` |
| `hard` | ±10 像素，±30° | 15 | `starts_full_test15.json`（BC / RL 评估用的留出测试起点） |

- **像素换算成厘米：** 画面横向 1 像素约 0.96 cm，纵向约 0.61 cm。所以 ±5 像素约横向 ±4.8 cm、纵向 ±3.1 cm，±10 像素约横向 ±9.6 cm、纵向 ±6.1 cm。

**用法：** 在 BC 或 RL 命令后面加 `--difficulty`：

```bash
python scripts/data_collection/pusht_bc_policy_aloha.py --difficulty medium
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt rollout/pusht/rl/on/model_step_40000.pth --difficulty hard
```

- **确认生效：** 启动时会打印一行 `difficulty medium (+-5 px / +-30 deg): 20 starts from .../starts_medium.json`。
- **起点要手摆：** 还是按 `n` 换起点，把 T 摆到绿色轮廓上。`hard` 只有 15 个起点，`n` 到最后一个后会绕回第 1 个；`--start N` 里的 N 是在这一档起点里的序号（hard 是 0–14）。
- **输出目录按难度分开：** `easy` 保持原来的目录；`medium` / `hard` 在目录名后加 `_medium` / `_hard`。例如 RL 默认是 `data/real_rl_runs/on_model_step_40000_hard/`，BC 默认是 `data/real_bc_runs/<日期>_hard/`。用 `-o` 指定目录时不会加后缀。
- **每个回合都记了难度：** `episodes.jsonl` 里有 `difficulty` 字段（`easy` / `medium` / `hard`，用 `--starts` 时是 `custom`），也有 `starts`（起点文件）和 `start_draw`（第几个起点）。
- **别的起点文件：** 用 `--starts <json>`，不能和 `--difficulty` 一起用（一起用会直接报错退出）。
- **报 `starts file not found`：** 说明 `rollout/pusht/` 里缺这一档的文件。`starts_medium.json` 是 2026-11-08 才加的，旧版 rollout 包里没有，把它拷到 `rollout/pusht/`（和 `starts.json` 放一起）。

**改某一档的范围，或者新增一档：**

1. 做一个起点 json，格式和 `starts.json` 一样：`home_m` 加 `draws[].T_start = [cx, cy, 角度]`（128 像素画面里的像素和度）。生成方法见 `rollout/pusht/starts.json` 里的 `recipe`：在盒子里均匀抽，丢掉和任一 demo 起点距离小于 4 像素且角度差小于 6° 的。
2. 把文件放进 `rollout/pusht/`。
3. 改 `scripts/data_collection/keyboard_control_aloha.py` 顶部的 `DIFFICULTY_STARTS`（这一档用哪个文件）和 `DIFFICULTY_RANGE`（启动时打印的说明文字）。新增一档的话，两个字典各加一行，`--difficulty` 的选项会自动跟着多一个。
4. `python rollout/check_package.py` 自检。

## 安全保护（2026-10-19 起，BC 和 RL 脚本都有）

限值都写在 `scripts/data_collection/rollout_safety.json` 里，直接改数字即可；也可以用 `--safety <另一个 json>` 指定别的文件。启动时会打印 `[safety] ...` 显示当前生效的限值。

- **位置边界：** 每条臂都有一个世界坐标 xy 方框，所有指令（策略输出和回 HOME）都会被裁剪到方框内。回合进行中，如果夹爪的实际位置超出方框 3 cm 以上，就安全停止。
  - 默认方框等于世界模型的训练范围，也就是说**不比以前更严**。需要更严的话，按桌面区域把数字改小。
  - 相机窗口里用细线画出两个方框：青色是右臂，品红是左臂。实线是腕部（FK 参考点 `ee_arm_link`，也就是指令和方框所指的那个点）能到的范围，点线是此时手指能到的范围（手指在腕部前方约 9.7 cm）。
  - 越界检查用的是**真实**的腕部位置（`wrist_world_xy`）。数据集定义的位置会被裁剪到工作空间边界：比如上电后的初始姿态比 HOME 还靠后 5.8 cm，但读出来却正好在 HOME 线上。
  - 画图用的是 `camera_calib_arms.json`，每条臂单独标定。bundle 里的 `calib.json` 水平比例小了 35%，而且右臂底座的配置和实际有约 3° 偏差，所以不再用它画图。
- **必须先回 HOME：** 腕部离 HOME 超过 1 cm 时按 `c` 会被拒绝，提示先按 `h`。
- **电流边界：** 每个关节的电流绝对值连续 3 个周期（0.3 秒）超过限值，或者任意关节一次超过 3000 mA，就安全停止。
  - 默认限值：waist、shoulder、elbow 2000 mA，forearm_roll、wrist_angle 1500 mA，wrist_rotate 800 mA，夹爪不检查。
  - 正常 rollout 中最大大约 1.1 A。10-19 那次 waist 过载是 3–4.5 A。
- **停止踏板 `s`：** 在 running 和 homing 时都会立即停止。控制循环在等待下一个周期时如果收到 `s`，会马上被唤醒，大约 5 ms 内处理。
- **安全停止做什么：** 把两个夹爪的指令设为它们当前的实际位置，让电机不再继续用力；然后结束并保存回合。`episodes.jsonl` 里 `ended` 记为 `stopped` / `overcurrent` / `out_of_bounds` / `quit`，原因写在 `safety_stop` 里。之后不再发任何指令，直到你按 `h` 或 `c`。窗口最后一行会显示 `STOP: ...`。
- **启动时会要求踩一次停止踏板确认**，确认后才进入 Ready；如果收到的不是 `s`，会打印出实际收到的键。加 `--skip-stop-check` 可以跳过。
  - 踏板是作为键盘输入的，**只有你的桌面会话正在显示在屏幕上时，脚本才能收到**。这台机器同时有好几个人登录，如果有人切换了用户，踏板就失效了。启动时的确认可以发现这个问题。
- **电机故障检查：** 启动时和每次按 `c` 之前，都会读取两条 puppet 所有电机的 `Hardware_Error_Status`。有电机报错时拒绝开始，提示按 `r`。10-21 就有三个回合是在 waist 已经断电的情况下跑的。
- **安全停止后会在 3 秒内每个周期都重新发送锁定指令**，不再只发一次。只发一次时，被卡住的 waist 会一直顶着剩下的偏差，10-21 有两次就是在停止之后过载的。
- **同一时间只能运行一个 rollout：** 如果还有别的 rollout 进程（比如之前用 Ctrl+C 退出后残留的），脚本会拒绝启动，并打印要 kill 的 PID。
- 按 `q` 退出时也会先锁定位置再保存。按 `Backspace` 时，在弹出确认之前也会先锁定位置。

## 3. 一个回合

键盘是全局监听的，不需要点窗口。

| 按键 | 作用 |
|---|---|
| `n` | 切到下一个起点（绿色 T）。20 个起点顺序固定（0–19），所以 BC 和 RL 可以按起点一一配对 |
| `h` | 两个夹爪回 HOME（每 10 Hz 周期移动 5 mm） |
| `c` | 开始：策略开始控制并录制，成功（4 px 且 6°）或到 `--cap` 步（默认 400）时自动停止 |
| `s` | 提前停止并保存 |
| `Backspace` | 放弃这一回合（按 `y` 确认，其他任意键取消） |
| `r` | **重做这个起点**：锁定位置 → 丢弃正在跑的回合，或刚保存的那一回合（按 `y` 确认，其他任意键取消，不用回车，也不用切换窗口）→ 自动重启报错的电机（先断开力矩重启，再把目标设为当前位置，最后上力矩，所以不会突然动）→ 回到那个回合的起点。之后按 `h`、`c` 重新采集 |
| `m` | **保留并继续**：锁定位置 → 保留这一回合（正在跑的会停止并保存，`ended = stopped`；刚保存的保持不变）（按 `y` 确认）→ 自动重启报错的电机 → 切到下一个起点。之后按 `h`、`c` 继续 |
| `q` | 退出（正在跑的回合会先保存） |

步骤：

1. 按 `n` 选起点，把真实的 T 摆到绿色轮廓上。窗口第二行 `T vs start` 显示摆放误差，出现 `OK` 就说明摆好了。
2. 按 `h` 回 HOME，等状态从 `homing` 变回 `idle`。
3. 按 `c` 开跑。人离开桌面，手不要进入画面。

保护机制：
- T 已经在红色目标上时按 `c` 不会开跑。
- 不到 5 步就结束的回合会被自动丢弃，不会保存。

## 4. 结果

```
data/real_rl_runs/<on|off>_model_step_<N>/   # 每个 ckpt 一个目录；--strategy base 存到 <...>_base/。BC 脚本存到 data/real_bc_runs/<日期>/；可用 -o 改
├── episodes.jsonl            # 每回合一行：起点、ended (success/cap/stopped)、first_success_step、摆放误差、ckpt
├── episode_N.hdf5
├── policy_log/episode_N.npz  # 每步的 state、指令、T 与目标的误差、是否成功
└── videos/N/
    ├── 0.mp4                 # 相机原始视频（30 fps）
    └── annotated.mp4         # 策略窗口录屏（10 fps）：起点、目标、指令、误差
```

统计成功数：

```bash
python -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1])]; print(sum(x['ended']=='success' for x in r), '/', len(r))" data/real_rl_runs/<ckpt 名>/episodes.jsonl
```

RL 脚本默认按 ckpt 分目录存放：`model_step_<N>.pth` 前面会加上它所在的文件夹名，例如 `--ckpt rollout/pusht/rl/on/model_step_40000.pth` 存到 `data/real_rl_runs/on_model_step_40000/`，off 的 40k 存到 `off_model_step_40000/`，不会混在一起。其他文件名照旧，例如 `v2sb_rgb_s42_step24000.pth` 存到 `data/real_rl_runs/v2sb_rgb_s42_step24000/`。同一个 ckpt 分几次跑，结果会接着存进同一个目录（编号接着往后排，`episodes.jsonl` 接着追加），重新启动后按 `n` 跳到还没跑的起点即可。真机成功数记下来发给 Yiru。

删除坏回合：`episode_N.hdf5`、`policy_log/episode_N.npz`、`videos/N/` 一起删，再删掉 `episodes.jsonl` 里对应的那一行。下一回合的编号取已有的最大编号 + 1，所以删掉中间的回合不会导致覆盖。

## 故障排查

| 现象 | 处理 |
|---|---|
| `FileNotFoundError: rollout/...` | 硬盘没挂载，或者软链接坏了：`ls -l rollout` 应该指向 `/media/yiruwu/Backup/rollout` |
| `its frozen BC is not the bundle's ...` / `env.specific.goal ... refusing` | 这个 ckpt 不是在 `rollout/pusht/bc.pt` 上训的（比如旧包里的），换一个 ckpt，不要强行运行 |
| `PytorchStreamReader failed reading zip archive` | ckpt 文件不完整（下载或解压没完成），用 `check_package.py` 检查，重新下载 |
| `T not detected` | 光照或遮挡导致检测不到 T，确认手、线没有挡住画面 |
| `Warning: control loop below 9 Hz` | 关掉其他占用 GPU/CPU 的程序，或者减少 `--num-samples` |
| 其他（臂失控、cv2、numpy 等） | 见 [REAL_ALOHA.md](REAL_ALOHA.md) 的故障排查 |
