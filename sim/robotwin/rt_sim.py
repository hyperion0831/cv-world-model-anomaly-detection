# === REFERENCE === outputs/diagnostics/robotwin_sim_eval_20260917/code/rt_sim.py (md5 308f252d, identical to robo01
# bottle_yaw10_rl_20261108/simeval/eval17/rt_sim.py), copied 2026-11-13 for branch simulator_rl. Every deviation from the source is
# marked CHANGED / ADDED (2026-11-13); `diff` the two files to review.
"""Local RoboTwin adjust_bottle simulator bootstrap for closed-loop BC evaluation (2026-09-17).

Runs in the `robotwin_sim` conda env (clone of iws + sapien 3.0.0b1 / mplib 0.2.1 / toppra 0.6.9).
RoboTwin code + a 0.82 GB asset subset live in /mnt/slow/robotwin_local/RoboTwin
(rsynced from robo02; the RoboTwin tree itself is never edited). Everything that has to differ
from robo02 is patched here, in-process, and is listed in PATCHES below. See
outputs/diagnostics/robotwin_sim_bc_feasibility_20260916/report.md for why each patch exists.

Usage:
    import rt_sim
    rt_sim.boot()                         # must run before anything imports `envs`
    args = rt_sim.load_args()             # wm50_w0.yml, built exactly like collect_data.main
    env = rt_sim.make_env()
    rt_sim.setup(env, args, seed)         # -> scene of that seed, arm at home
    rgb = rt_sim.head_rgb(env)            # (180, 320, 3) uint8, RGB
    ...
    rt_sim.close(env)
End every process with rt_sim.hard_exit(code): with curobo stubbed the interpreter segfaults
on normal teardown (exit 139), so results must be flushed first and os._exit used.
"""
import importlib.abc
import os
import re
import sys
import types

RT = os.environ.get("ROBOTWIN_ROOT", "/mnt/slow/robotwin_local/RoboTwin")   # CHANGED (2026-11-13): env var ROBOTWIN_ROOT (default = the workstation's RoboTwin 2.0 copy, commit 30954692)
DENOISER = os.environ.get("RT_DENOISER", "optix")

PATCHES = [
    "curobo: import blocked + name-only stub modules (robot.py:15 hard-imports CuroboPlanner; no Blackwell curobo build)",
    "Robot.set_planner: build only the two MplibPlanners and alias left/right_planner to them "
    "(plan_grippers is identical in both planners, planner.py:247-256 vs :425-434)",
    "sapien.render.set_ray_tracing_denoiser: forced to $RT_DENOISER (default 'optix'); _base_task.py:217 "
    "asks for 'oidn', whose bundled OIDN 2.0.1 rejects SM 12.0 and silently returns un-denoised frames",
]

_BOOTED = False


class _CuroboBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "curobo" or name.startswith("curobo."):
            raise ImportError("curobo blocked by rt_sim")
        return None


class _NoCurobo:
    def __init__(self, *a, **k):
        raise RuntimeError("curobo is stubbed in rt_sim; the scripted expert planner is unavailable")


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def boot():
    """Install every patch. Idempotent. Changes cwd to the RoboTwin root (assets use relative paths)."""
    global _BOOTED
    if _BOOTED:
        return
    os.chdir(RT)
    for p in (RT, os.path.join(RT, "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    sys.meta_path.insert(0, _CuroboBlocker())
    _stub("curobo"); _stub("curobo.types")
    _stub("curobo.types.math", Pose=_NoCurobo); _stub("curobo.types.robot", JointState=_NoCurobo)
    _stub("curobo.wrap"); _stub("curobo.wrap.reacher")
    _stub("curobo.wrap.reacher.motion_gen", MotionGen=_NoCurobo, MotionGenConfig=_NoCurobo,
          MotionGenPlanConfig=_NoCurobo, PoseCostMetric=_NoCurobo)
    _stub("curobo.util", logger=types.SimpleNamespace(setup_logger=lambda **k: None))
    _stub("curobo.util.logger", setup_logger=lambda **k: None)

    import sapien.render as sr
    _orig = sr.set_ray_tracing_denoiser
    sr.set_ray_tracing_denoiser = lambda name: _orig(DENOISER)

    from envs.robot import robot as rmod
    from envs.robot.planner import MplibPlanner

    def set_planner(self, scene=None):
        self.communication_flag = False
        self.left_mplib_planner = MplibPlanner(self.left_urdf_path, self.left_srdf_path, self.left_move_group,
                                               self.left_entity_origion_pose, self.left_entity,
                                               self.left_planner_type, scene)
        self.right_mplib_planner = MplibPlanner(self.right_urdf_path, self.right_srdf_path, self.right_move_group,
                                                self.right_entity_origion_pose, self.right_entity,
                                                self.right_planner_type, scene)
        self.left_planner = self.left_mplib_planner
        self.right_planner = self.right_mplib_planner

    rmod.Robot.set_planner = set_planner
    _BOOTED = True


def load_args(task_config="wm50_w0", task_name="adjust_bottle"):
    """collect_data.main's argument construction, verbatim minus printing (scripts/collect_data.py:77-148)."""
    import yaml
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH

    with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml"), "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"] = task_name
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
    emb = args.get("embodiment")
    assert len(emb) == 1, emb
    robot_file = emb_types[emb[0]]["file_path"]
    args["left_robot_file"] = robot_file
    args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True

    def emb_cfg(rf):
        with open(os.path.join(rf, "config.yml"), "r", encoding="utf-8") as f:
            return yaml.load(f.read(), Loader=yaml.FullLoader)

    args["left_embodiment_config"] = emb_cfg(robot_file)
    args["right_embodiment_config"] = emb_cfg(robot_file)
    args["embodiment_name"] = str(emb[0])
    args["task_config"] = task_config
    emb_dir = re.sub(r"[^A-Za-z0-9_]+", "_", str(emb[0])).lower()
    args["save_path"] = os.path.join(args["save_path"], task_config, task_name, emb_dir)
    return args


def make_env(task_name="adjust_bottle"):
    boot()
    import importlib
    mod = importlib.import_module(f"envs.{task_name}")
    return getattr(mod, task_name)()


def setup(env, args, seed, now_ep_num=0):
    nargs = dict(args)
    nargs.update(need_plan=False, render_freq=0, save_data=False)
    env.setup_demo(now_ep_num=now_ep_num, seed=int(seed), **nargs)
    return env


def head_rgb(env):
    env._update_render()
    env.cameras.update_picture()
    return env.cameras.get_rgb()["head_camera"]["rgb"]


# ADDED (2026-11-13): the head camera alone. head_rgb() renders and reads EVERY static camera (head 320x180 AND the 320x240 front camera
# of the aloha-agilex embodiment config) to return one of them; this renders only the head camera, with the same uint8 conversion as
# Camera.get_rgba (envs/camera/camera.py:334-337). tests/robotwin/test_render_equiv.py checks it is bit-identical to head_rgb().
def head_only_rgb(env):
    env._update_render()
    cams = env.cameras
    cam = cams.static_camera_list[cams.static_camera_name.index("head_camera")]
    cam.take_picture()
    return (cam.get_picture("Color") * 255).clip(0, 255).astype("uint8")[:, :, :3]


def close(env):
    env.close_env(clear_cache=False)


def denoiser():
    import sapien.render as sr
    return sr.get_ray_tracing_denoiser()


def hard_exit(code=0):
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)
