"""RoboTwin 2.0 physics for the local controllers: adjust_bottle (ab), handover_block (hb), lift_pot (lp).

Runs in the robotwin_sim conda env (sapien 3.0.0b1, mplib); the RoboTwin tree is $ROBOTWIN_ROOT (default
/mnt/slow/robotwin_local/RoboTwin, commit 30954692, never edited -- rt_sim patches in-process). Importing this package does not import
RoboTwin; rt_sim.boot() does (and chdirs to ROBOTWIN_ROOT), and such a process must end with rt_sim.hard_exit().

  spec.py           TaskSpec: starts/<task>.json + specs/<task>.json; the units (state / command / BC action, affine, box). Pure numpy.
  vendored (each with a === REFERENCE === header; every deviation marked CHANGED): rt_sim.py (boot / render), arx5_kinematics.py
  (URDF chain, head camera projection), ee8_driver.py (left-arm DLS IK driver), lp_sim.py (two-arm BiDriver, lift_pot scene, pre-roll),
  hb_sim.py (handover_block scene), aa_rep.py (the yaw10 bottle BC's axis-angle action); ab_sim.py assembles the adjust_bottle scene.
Used by rl/dice/local_ctrl.py (RobotwinSimArm / RobotwinBimArm) through rl/dice/robotwin_ctrl_server.py and robotwin_bim8_ctrl_server.py,
and by rl/dice/delta_action.py (the lp / hb / ab units). The move_pillbottle_pad simulator is sim/move_pillbottle_pad.
"""
