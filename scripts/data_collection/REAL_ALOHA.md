# 真机 ALOHA 数据采集

每个新开的终端都要先运行下面这段环境设置。所有命令都在仓库根目录下运行。

```bash
source /opt/ros/noetic/setup.bash
source /home/chenhao/interbotix_ws/devel/setup.bash
conda activate iws
cd ~/Documents/yiru/iws-rl
```

## 1. 启动 ROS（终端 A）

```bash
roslaunch aloha 4arms_teleop.launch
```

这一步会启动 `master_left`、`master_right`、`puppet_left`、`puppet_right` 四个 `xs_sdk` 驱动。采集期间这个终端要一直开着。

## 2. 采集（终端 B）

```bash
pkill -f collect_real_aloha                  # 清掉之前残留的采集进程
rostopic echo -n1 /puppet_right/joint_states/position   # 检查一下：应该是正常的关节角，不是一排 -3.14
python scripts/data_collection/collect_real_aloha.py -o outputs/<任务名> -cs 239222303383 -cm bimanual_push
```

- `-cs 239222303383` 是顶部的 D455 相机，录下来存为 `camera_0`。查看所有相机的序列号：`rs-enumerate-devices -s`。
- `-cm bimanual_push` 是 IWS 用的 4D 动作模式，见下面一节。
- 每条默认 2000 步（10 Hz，约 200 秒）后自动保存；`-ts 300` 可以改成 300 步。

### `bimanual_push`：4D 动作，固定高度和姿态

动作是 `[x_R, y_R, x_L, y_L]`，也就是两个夹爪在世界坐标系下的平面位置，右臂在前。

- **master 只提供 xy**：对 master 关节做正运动学，只保留世界坐标系下的 (x, y)，master 的高度和旋转都会被丢掉（`interactive_world_sim/utils/action_utils.py` 中 `joint_pos_to_action_primitive`）。
- **puppet 的高度和姿态固定**：xy 加上固定高度 z = 0.10 m、固定姿态（绕 y 轴固定俯仰 5π/12，没有 roll 和 yaw），用逆运动学算出 puppet 关节角。夹爪始终闭合（`action_primitive_to_joint_pos`）。
- **为什么必须在采集时固定**：IWS 训练时会从 puppet 实际的关节角重新算 4D 动作（`real_aloha_dataset.py`）。用 `joint` 模式采集的话，puppet 的高度和旋转都会变化，而 4D 动作表达不了这些变化。

注意：
1. `Ready!` 之后，puppet 会自己从初始姿态移动到固定姿态的位置（关节速度限制在 1 rad/s），不要站在它的运动范围里。
2. 指令要经过低通滤波和速度限制，操作起来比 `joint` 模式略显迟滞。
3. 工作空间有限位：在每条臂自己的底座坐标系下，前后 0.25 ~ 1.0 m，左右 ±0.25 m。初始姿态正好在 0.25 m 的边界上，所以把 master 往自己底座方向拉，puppet 不会再往后退。
4. 推的高度 z = 0.10 m 写在 `action_primitive_to_joint_pos` 的 `bimanual_push` 分支里。物体或桌面高度不同的话，改这个数。
5. IWS 默认的数据配置 `configurations/dataset/real_aloha_dataset.yaml` 用两个视角 `[camera_0_color, camera_1_color]`。只用顶部相机采集的话，训练时要把 `obs_keys` 改成 `[camera_0_color]`。

### 启动手势

1. puppet 自动移动到初始姿态。
2. 终端打印 `Close the gripper to start` 后，**先 master_right，再 master_left**：一只手扶住 master 臂，另一只手捏合夹爪。捏合后这条 master 会断电变软，不扶着会往下掉。
3. 终端打印 `Ready!`，同时弹出预览窗口。从这时起 puppet 实时跟随 master，但还没有开始录制。

### 按键

键盘是全局监听的，不需要点窗口。也因为是全局监听，采集过程中不要在别的窗口打字。

| 按键 | 作用 |
|---|---|
| `C` | 开始录制一条 |
| `S` | 结束并保存（到步数上限时也会自动保存） |
| `Backspace` | 放弃**正在录**的这一条（需要在终端输入 `y` 确认，确认期间遥操作会暂停） |
| `R` | 换一张参考目标图（只显示在窗口里，不会存进数据） |
| `Q` | 退出（正在录制时先按 `S`，否则这一条会丢失） |

### 数据格式

```
outputs/<任务名>/
├── episode_0.hdf5        # 关节、动作、图像
├── episode_1.hdf5
└── videos/
    ├── 0/0.mp4           # camera_0 原始视频
    ├── 0/multi_cam.mp4   # 预览窗口录像
    └── 1/...
```

**删除坏数据时要注意**：下一条的编号 = 启动时目录里 `.hdf5` 文件的数量。如果删掉中间的某一条，下次启动会覆盖编号最大的那条。所以：
- 只直接删除**最新**的一条，`episode_N.hdf5` 和 `videos/N/` 要一起删；
- 中间有坏的，先记下编号，等全部采完再统一清理。

## 3. 休眠（终端 B）

1. 采集窗口：先按 `S` 保存，再按 `Q` 退出。
2. 用手把两条 master 放回休息位置。
3. 让 puppet 休眠：
   ```bash
   python interactive_world_sim/real_world/robot_sleep.py --left --right
   ```
   它会把两条 puppet 移动到折叠姿态，然后关闭力矩。运行时出现 `Would exceed position limits on joint 1` 是正常的。
4. 终端 A 按 Ctrl+C 停掉 ROS，最后再断开机械臂电源。

## 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 某条臂突然不受控制；关节读数全是 −3.14 | 这条臂的 U2D2 从 USB 掉线后又重连，`xs_sdk` 还连着旧设备（`dmesg -T \| grep -i ftdi` 能看到 `USB disconnect`） | 按 `S` 停止录制，再按 `Q` 退出采集，然后在终端 A 按 Ctrl+C 并重新运行 `roslaunch`。当时正在录的那一条数据是坏的。如果反复掉线，检查这条臂 USB 线的两头、走线和 12V 电源 |
| `[ERROR] Please set the group's 'profile type' to 'time'` / `Please set the gripper's 'operating mode'...` | interbotix SDK 初始化时的配置提示，ALOHA 本来就是这样配置的 | 忽略 |
| `Would exceed position limits on joint 1` | puppet 从休眠姿态出发时，joint 1 稍微超出了软限位 | 忽略 |
| `extrinsics_path ... does not exist, using identity matrix` | 这台相机没有标定外参 | 只采图像和关节数据时可以忽略 |
| `ModuleNotFoundError: interbotix_xs_modules` | 这个终端没有 source ROS | 先运行最上面那段环境设置 |
| `cv2.imshow ... The function is not implemented` | `opencv-python-headless` 覆盖了带 GUI 的 cv2 | `uv pip uninstall opencv-python-headless && uv pip install --reinstall-package opencv-python --reinstall-package opencv-contrib-python opencv-python==4.10.0.84 opencv-contrib-python==4.10.0.84` |
| `numpy.dtype size changed` | numpy 被升级到了 2.x，h5py 3.7 不兼容 | `uv pip install numpy==1.26.4` |
| 终端出现 `Real frequency is too low!` | 跟不上 10 Hz 的控制频率 | 减少相机数量，关掉其他占用 CPU 的程序 |
