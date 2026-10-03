# VX300S initialization geometry

`vx300s.urdf` is an unmodified copy of the model used by the official
`yixuan_utilities.kinematics_helper.KinHelper("trossen_vx300s")`.

- Source repository: https://github.com/WangYixuan12/yixuan_utilities
- Pinned commit: `805ea8bbb58eb2bf727d05970b7e287c99b82b42`
- Source path: `src/yixuan_utilities/assets/robot/trossen_description/vx300s.urdf`
- Git blob SHA-1: `e98e67c37848a8273d186c98c395692afbbff08d`
- Raw source: https://raw.githubusercontent.com/WangYixuan12/yixuan_utilities/805ea8bbb58eb2bf727d05970b7e287c99b82b42/src/yixuan_utilities/assets/robot/trossen_description/vx300s.urdf
- License: `LICENSE.yixuan_utilities`, MIT, copyright 2024 Yixuan Wang.

Only the kinematic chain from `vx300s/base_link` to `vx300s/ee_arm_link`
is evaluated. Meshes are unnecessary for this initialization and are not included.
This does not run a physical simulator or replace the world model.

Behavior follows the official IWS repository's `bimanual_push` branch in
`interactive_world_sim/utils/action_utils.py`: FK, robot-local X/Y clipping,
then the stored robot-to-world base transform. The original gripper conversion
does not change this end-effector frame because both fingers are downstream.

`obs/ee_pos` is recorded by `aloha_bimanual_puppet.py` as one flattened
XYZ/RPY/gripper vector per robot, expressed in the first robot's base frame.
It is used for numerical validation only, not as the runtime action source.

`kinematics_validation.json` records validation against all 1,000 frames
(2,000 arm poses) in the five downloaded official PushT validation episodes.
The maximum positional difference from independently stored end-effector XYZ
is 8.62 micrometers. Applying the same robot-local clipping to those stored
positions gives world XY actions within 2.36 micrometers of this helper.
Rotation matrix elements agree within 2.01e-5. This verifies initialization
geometry; it does not assess world-model prediction quality.
