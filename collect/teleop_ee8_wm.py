"""Keyboard teleoperation of the RoboTwin adjust_bottle world model, 8-d EE action.

=== REFERENCE ===
Structure and the "no key, no time" contract follow scripts/inference/teleoperate_keyboard.py
(Yixuan's PushT/ALOHA WM teleop: keys -> action delta -> dynamics_forward on a sliding
10-frame window -> render) and collect/teleop_wm.py (our PushT port: GUI-free
`Session.tick(keys)`, KeyReader from yixuan_utilities). The 14-d joint-space teleop
(collect/teleop_robotwin_wm.py on branch robotwin-teleop) is superseded: the action of
this model IS the end-effector pose, so there is no URDF, no FK/IK and no arm switch.

World model contract (stage-2 config, verified in outputs/robotwin_wm/ee8/dream_video_cache.py):
  * n_tokens = 10: the dynamics is trained (terminal_only) to denoise frame 10 given 9
    nearly-clean frames, so every rollout starts from 9 REAL frames + their 9 actions
    (feedback: never fabricate a warm start), then one new action per tick. --warm must
    therefore equal n_tokens-1; anything else is refused instead of silently degrading.
  * action[i] produces frame[i] (co-located): the 10-action window is the 9 warm actions
    plus the new command; the returned latent is the frame that command produces.
  * a stage-3 checkpoint (decoder-only finetune) MUST be built with the stage-2 run
    config: the stage-3 run has dataset.horizon=1, which would build n_tokens=1 and
    silently turn the warm start into a cold start.
  * attention is pinned to the MATH SDPA backend and every step/decode is seeded, so a
    --script run is bit-reproducible (the EFFICIENT kernel jitters the latent by ~1e-4;
    --fast_attn restores it for interactive use if the GPU is slow).

Action layout (configurations/dataset/robotwin_ee8_dataset.yaml):
    [x, y, z, qw, qx, qy, qz, gripper]   left arm, WORLD frame, metres,
    quaternion scalar-first and SIGN-CONTINUOUS in time, gripper 1 = open / 0 = closed.
Measured on the default cache data/robotwin/ab_ee8_slow_s20260924 (CHANGED 2026-09-28, was ab_ee8_leftcoke;
val: 47 episodes / 9934 frames; train: 4226 / 941,991 frames @10 Hz):
  * the pose equals the recorded fl_link6 pose (fk_pairs.json), so the tool axes are
    x = pointing, y = finger-opening, z = the third axis; at home x -> world +y,
    y -> world -x, z -> world +z.
  * screen axes coincide with world axes (camera looks along +y, tilted down):
    right = +x, forward (into the screen) = +y, up = +z. Jog mapping is the identity.
  * per-frame step, frames that move: |dxyz| p50 4.2 mm / p90 11.3 mm (plain demos 4.9 / 11.7);
    rotation p50 1.24 deg / p90 3.32 deg (plain demos 1.23 / 3.18). Counted only over the steps that translate
    (> 1 mm) or rotate (> 0.5 deg) the medians are 4.9 mm and 1.75 deg. Defaults 5 mm / 1.7 deg (user 2026-09-28,
    after the old 15 mm / 5 deg drove the slow WM 3x faster than its data), caps 11.3 mm / 3.32 deg = the slow p90.
    (ab_ee8_leftcoke: 13.3 / 32.8 mm, 3.95 / 9.51 deg, which gave the old 15 mm / 5 deg and caps 30 / 10.)
  * gripper moves in steps of exactly 0.125 per frame (8 frames open -> closed) in every
    episode kind except the near-miss ones (nearmiss_S1/S2/S3 close at 0.111, 0.125, 0.2 or
    0.333 per frame); the key sets a target and the command ramps at 0.125. Re-opening and a
    second close exist ONLY in near-miss episodes (214 of 4226 train episodes re-open, none of
    the plain / perturbed / explore ones): a second press of `g` is honoured and flagged on the
    status bar and in the recording. (ab_ee8_leftcoke: 0.1256, never re-opens.)
  * the expert's grasp -> lift rotation is a single 109-131 deg turn (p10-p90) about the tool-frame
    axis ~(-0.56, -0.59, +0.58) (body diagonal, 435 plain demos; identical on ab_ee8_leftcoke). With the key
    semantics below that axis is the chord  u + i + j, because simultaneous rotation
    keys are summed and normalised into one axis (one tick still turns exactly one step).

Keys (12 motion keys + gripper, as requested; auxiliaries after the bar):
    w/s  forward/back (+y/-y)   a/d  left/right (-x/+x)   r/f  up/down (+z/-z)
    i/k  about tool -y/+y (finger axis)     = nose up/down   AT THE HOME POSE
    j/l  about tool +z/-z                   = nose left/right AT THE HOME POSE
    u/o  about tool -x/+x (pointing axis)   = roll
    g    toggle gripper (target 1 <-> 0, ramps 0.1256 per step)
    | .  hold: advance one step without moving   [ ]  jog scale x0.7 / x1.4
    | Esc/x  scrap the take, back to the warm start   n  next warm-start episode (REFUSED while
    |        the take is unsaved -- v first, or x to scrap)   q  quit
    | v      save (REFUSED when nothing new has been dreamed since the last save or reset).
    |        save() does NOT clear the buffer, so press n or x right after v, or a later v
    |        writes a second file that is a superset of the first.
    --split train and --episodes both REQUIRE an explicit --start (see the --start help): 0 is
    the BC start (frames 0..8, what RoboTwinWMWrapper.reset() produces), auto is the grasp point.
The rotation axes travel WITH the gripper (--rot_frame tool, default), so "nose up" is
only literal while the gripper points forward; the on-screen gizmo draws the CURRENT
axes of i (green), j (blue) and o (red) at the wrist -- trust the gizmo, not the words.
--rot_frame world uses fixed screen axes instead (i: about +x, j: about +z, o: about +y);
at the home pose the two frames coincide.

Data source: the cache `<data>/<split>/cache.zarr.zip` (the exact frames training consumed)
plus `<data>/manifest.json` for the episode kinds; --episode is the LOCAL index within that
split, i.e. the row number in `meta/episode_ends` (--split val, the default, keeps the
original behaviour). A train-split start is how the BC starts are driven: their local indices are
the `cache_ep` of a selection.json (CHANGED 2026-09-28: collect/run_teleop_slow25.sh drives the 25 starts
of data/dice/robotwin_slow_bottle30_diverse; the older robotwin_bottle20/30_diverse sets index
ab_ee8_leftcoke and need --data data/robotwin/ab_ee8_leftcoke)
(same convention as rl/dice/convert_robotwin.py:open_cache, which asserts the order).
--episodes <i,j,...> pins a fixed ring of starts, so `n` cycles exactly those and the
checkpoint is loaded once for the whole collection session.
Recordings: `<out>/ep{N:03d}.hdf5` with /action (T,8) raw and /obs/images/head_camera
(T,128,128,3); the first `warm_frames` rows are real, the rest dreamed (attrs['meta']).
An interactive session that ends with unsaved dreamed frames (q, Ctrl-C, an exception)
writes `ep{N:03d}_autosave.hdf5`.

CHANGED (2026-11-26; user: "给所有robotwin的iws都部署类似于adjust bottle那种low controller"): --local_ctrl robotwin_sim
(default) = the bottle RL env's controller (rl/dice/local_ctrl.RobotwinSimArm: the RoboTwin simulator's left arm and ee8 driver in a
child process of the simulator's python, the bottle out of reach) executes each jog target; the world model gets the pose the arm
REACHES and the next jog is added to it. Needs --sim_python / --sim_repo / --robotwin_root (or ROBOTWIN_SIM_PYTHON /
ROBOTWIN_SIM_REPO / ROBOTWIN_ROOT); the world model's action affine must be the simulator's (sim/robotwin/specs/ab.json; true for
adjust_bottle_mid_wm and adjust_bottle_wm). --local_ctrl none = the target taken as reached (as before). Saved: /action = what the
world model consumed, /cmd = the targets sent (the first warm rows = /action); attrs local_ctrl. The position range was already
the physics box: the bottle models' training range IS the simulator's box (both from the same affine).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from rl.reward.teleop_advisor import RewardAdvisor, DEFAULT_SOCKET   # CHANGED (2026-10-15): live Robometer panel; off unless toggled (m / --robometer)

OBS_KEY = "head_camera"
ACTION_DIM = 8
GRIP = 7                                    # gripper index in the action
# CHANGED (2026-09-28): GRIP_STEP measured on the slow data (ab_ee8_leftcoke: 0.1256; both close in 8 steps).
# Jog: user 2026-09-28 "我希望把新数据的teleop改成5mm 1.7 degree" (the slow data's medians over translating /
# rotating steps are 4.9 mm / 1.75 deg); caps = the slow data's p90. The old 15 / 5, 30 / 10 came from ab_ee8_leftcoke.
GRIP_STEP = 0.125                           # per-frame gripper change in the data (all non-near-miss kinds)
JOG_MM, JOG_DEG = 5.0, 1.7                  # ~median step of the slow data
JOG_CAP_MM, JOG_CAP_DEG = 11.3, 3.32        # ~p90 of the slow data: never exceed
AXIS_NAMES = ("x", "y", "z", "qw", "qx", "qy", "qz", "grip")

# head camera of the RoboTwin aloha_agilex embodiment (data/robotwin_assets/fk_pairs.json):
# 320x180 pinhole, extrinsics = camera-to-world in the OpenGL convention (looks along -z).
# Verified by projecting the ee8 positions onto the val frames: marker sits on the wrist.
CAM_K = np.array([[217.2792205810547, 0.0, 160.0], [0.0, 217.2792205810547, 90.0], [0.0, 0.0, 1.0]])
CAM_E = np.array([[1.0, 0.0, 0.0, -0.032], [0.0, 0.8, -0.6, -0.45], [0.0, 0.6, 0.8, 1.35], [0.0, 0.0, 0.0, 1.0]])
CAM_HW = (180, 320)

# RoboTwin's own success test, copied verbatim from envs/adjust_bottle.py:check_success
# (target_hight = 0.9; qpose_tag == 0 is the only tag our train20 starts use):
#     bottle.get_functional_point(0)[0] < -0.15  and  [2] > 0.9
# The estimator below predicts exactly that point -- its training label is documented as
# "pos (3) bottle centre = functional point 0, world metres"
# (outputs/diagnostics/bottle_pose_20260915/code/build_bottle_pose_dataset.py).
SUCCESS_X, SUCCESS_Z = -0.15, 0.9
# CHANGED (2026-10-18, user: "现在开始只要抬起到一定高度就算成功"): --lift_z Z sets this; then the bottle test is the estimated
# z > Z alone (no x condition). None (the default) = RoboTwin's check_success as before; other importers never set it.
LIFT_Z: float | None = None
DEFAULT_ESTIMATOR = "outputs/diagnostics/bottle_pose_20260915/estimator.pt"

HELP_LINES = ("w/s fwd/back  a/d left/right  r/f up/down | i/k pitch(green)  j/l yaw(blue)  u/o roll(red)  g gripper",
              ". hold  [ ] scale  Esc/x scrap  n next-ep (v first)  v save (new frames only)  q quit   (u+i+j = lift axis)")
HELP = " | ".join(HELP_LINES)


# ----------------------------------------------------------------------------
# quaternion helpers (scalar-first, Hamilton product) -- numpy only
# ----------------------------------------------------------------------------
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate([[math.cos(th / 2)], math.sin(th / 2) * rv / th])


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotate_world(q: np.ndarray, rv_world: np.ndarray) -> np.ndarray:
    """Apply a world-frame rotation vector to orientation q (R_new = R(rv) @ R(q)),
    keeping the SIGN CONTINUITY the dataset enforces (dot(q_new, q) >= 0)."""
    qn = quat_mul(quat_from_rotvec(rv_world), q)
    qn = qn / np.linalg.norm(qn)
    return -qn if float(np.dot(qn, q)) < 0 else qn


def angle_between_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    d = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return math.degrees(2 * math.acos(min(1.0, d)))


# ----------------------------------------------------------------------------
# camera projection (for the on-screen EE marker only; nothing feeds the model)
# ----------------------------------------------------------------------------
class HeadCamera:
    _GL_TO_CV = np.diag([1.0, -1.0, -1.0])

    def __init__(self, K=CAM_K, E=CAM_E, shape_hw=CAM_HW):
        self.K, self.h, self.w = np.asarray(K, float), int(shape_hw[0]), int(shape_hw[1])
        w2cv = np.eye(4)
        w2cv[:3, :3] = self._GL_TO_CV
        self.world2cv = w2cv @ np.linalg.inv(np.asarray(E, float))

    def project(self, p_world: np.ndarray) -> tuple[np.ndarray, float]:
        pc = self.world2cv[:3, :3] @ p_world + self.world2cv[:3, 3]
        uv = self.K @ pc
        return uv[:2] / uv[2], float(pc[2])


# ----------------------------------------------------------------------------
# bottle pose read off the picture
# ----------------------------------------------------------------------------
class BottlePose:
    """ResNet-18 regressor: 128x128x3 uint8 RGB frame -> (functional-point-0 position in world
    metres, unit long-axis vector). Architecture and input normalisation are copied from
    outputs/diagnostics/bottle_pose_20260915/code/train_bottle_pose.py (Net + batch(aug=False)).

    IT READS THE PICTURE, so in a dream it reports where the WORLD MODEL drew the bottle, not
    where a physics engine would put it. Measured on held-out dream frames (report_dream.md):
    on plain_success-like rollouts the centre error is 0.23 cm p50 / 0.64 cm p90, but once the
    dream leaves that distribution the p90 blows up (gripper closed 31 cm, horizon 41+ 34 cm,
    perturbed_fail 38 cm). The binary calls survive better -- lifted(z>0.80) agrees with ground
    truth 0.977 of the time on dreams -- but this is a guide, never a ground truth.
    """

    def __init__(self, ckpt: str, device: str = "cuda"):
        import torchvision
        d = torch.load(ckpt, map_location="cpu")
        self.mu = d["pos_mu"].to(device).float()
        self.sd = d["pos_sd"].to(device).float()
        r = torchvision.models.resnet18(weights=None)
        r.fc = torch.nn.Linear(512, 6)
        r.load_state_dict({k[2:]: v for k, v in d["model"].items() if k.startswith("r.")})
        self.net = r.to(device).eval()
        self.dev = device
        self.ckpt, self.epoch = ckpt, int(d.get("epoch", -1))

    @torch.no_grad()
    def __call__(self, frame_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.ascontiguousarray(frame_u8)).to(self.dev)
        x = x.permute(2, 0, 1).float()[None] / 255.0
        o = self.net((x - 0.5) / 0.25)[0]
        pos = (o[:3] * self.sd + self.mu).cpu().numpy().astype(np.float64)
        up = torch.nn.functional.normalize(o[3:], dim=0).cpu().numpy().astype(np.float64)
        return pos, up


def bottle_ok(pos: np.ndarray) -> bool:
    """RoboTwin check_success for qpose_tag == 0, evaluated on an ESTIMATED point (CHANGED 2026-10-18: z > LIFT_Z alone when set)."""
    if LIFT_Z is not None:
        return bool(pos[2] > LIFT_Z)
    return bool(pos[0] < SUCCESS_X and pos[2] > SUCCESS_Z)


def success_test_text() -> str:                                   # CHANGED (2026-10-18)
    if LIFT_Z is not None:
        return f"estimated functional_point_0: z > {LIFT_Z} (lift only, no x condition)"
    return f"estimated functional_point_0: x < {SUCCESS_X} and z > {SUCCESS_Z}"


# ----------------------------------------------------------------------------
# data: the split cache
# ----------------------------------------------------------------------------
class SplitCache:
    """Episodes from `<data>/<split>/cache.zarr.zip` (frames uint8 THWC 128x128, actions (T,8))."""

    def __init__(self, data_dir: Path, split: str = "val"):     # CHANGED: was val-only
        import zarr
        from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
        register_codecs()                       # the cache is JPEG2000-compressed
        assert split in ("val", "train"), split
        self.split = split
        self.z = zarr.open(zarr.ZipStore(str(data_dir / split / "cache.zarr.zip"), mode="r"), mode="r")
        self.ends = self.z["meta/episode_ends"][:].astype(int)
        man = json.load(open(data_dir / "manifest.json"))
        self.meta = [e for e in man["episodes"] if e["split"] == split]
        assert len(self.meta) == len(self.ends), (len(self.meta), len(self.ends))
        # CHANGED: the same order assertion rl/dice/convert_robotwin.py:open_cache makes, so a manifest
        # regenerated out of step with the cache fails here instead of mislabelling `kind` in warm_source
        lens = np.diff(np.concatenate([[0], self.ends]))
        assert all(int(e["T"]) == int(t) for e, t in zip(self.meta, lens)), "manifest order != cache order"

    def __len__(self) -> int:
        return len(self.ends)

    def read(self, i: int) -> tuple[np.ndarray, np.ndarray, dict]:
        s = 0 if i == 0 else int(self.ends[i - 1])
        e = int(self.ends[i])
        return (self.z["data/head_camera"][s:e], self.z["data/action"][s:e].astype(np.float32),
                self.meta[i])


ValCache = SplitCache      # CHANGED: back-compat alias (teleop_smoke/smoke_replay.py imports it)


def grasp_frame(actions: np.ndarray) -> int | None:
    """First frame whose gripper command starts to close (None if it never closes)."""
    d = np.diff(actions[:, GRIP])
    idx = np.where(d < -1e-3)[0]
    return int(idx[0]) if len(idx) else None


# ----------------------------------------------------------------------------
# world model wrapper
# ----------------------------------------------------------------------------
class DreamModel:
    """Checkpoint + STAGE-2 run config (see module docstring for why).

    CHANGED (2026-09-27): the loading and the three native calls live in env/wm_core.py
    (WMSpec.robotwin = this class's former _load: stage-2 cfg, MATH attention, no overrides); this
    is the collector-facing surface over the shared core (raw actions in, uint8 frames out)."""

    def __init__(self, ckpt: str, run_cfg: str, device: str = "cuda", deterministic: bool = True):
        from env.wm_core import WMSpec, WorldModelCore
        self.core = WorldModelCore.get(WMSpec.robotwin(ckpt, run_cfg, deterministic), device)
        cfg = self.core.cfg
        assert int(cfg.dataset.horizon) == 10, (
            f"{self.core.spec.cfg_path}: dataset.horizon={cfg.dataset.horizon}; pass the STAGE-2 run dir (horizon 10), not a stage-3 run")
        assert self.core.action_dim == ACTION_DIM, self.core.action_dim
        self.dev = device
        self.model = self.core.model
        self.n_ctx = self.core.n_tokens - 1
        assert self.n_ctx >= 1, self.core.n_tokens
        self.res = self.core.resolution
        self.a_min, self.a_max = self.core.a_min, self.core.a_max        # training range, all 8 dims

    @torch.no_grad()
    def encode(self, frames_u8: np.ndarray) -> torch.Tensor:
        """(T,H,W,3) uint8 RGB -> (T,C,h,w) latent"""
        return self.core.encode(frames_u8)

    @torch.no_grad()
    def step(self, z_ctx: torch.Tensor, actions_raw: np.ndarray, seed: int) -> torch.Tensor:
        """z_ctx (n_ctx,C,h,w); actions_raw (n_ctx+1,8) with the LAST row the new
        command -> latent of the frame that command produces."""
        a = torch.from_numpy(np.ascontiguousarray(actions_raw)).float().to(self.dev)[None]
        a = self.model.normalizer["action"].normalize(a)
        return self.core.dynamics(z_ctx[None], a, seed=seed)[0, -1]      # (1, 1, C, h, w) -> (C, h, w)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, seed: int) -> np.ndarray:
        img = self.core.decode(z, seed=seed)                              # (3, H, W) float in [0, 1]
        return (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# session
# ----------------------------------------------------------------------------
class Session:
    def __init__(self, wm: DreamModel, cache: SplitCache, out_dir: Path, episode: int = 1,
                 start: str | int = "auto", warm: int = 9, scale: float = 1.0,
                 rot_frame: str = "tool", show_ref: bool = False,
                 episodes: list[int] | None = None,       # CHANGED: optional fixed ring of starts
                 estimator: "BottlePose | None" = None,   # CHANGED: live bottle readout
                 auto_advance: int = 0,                   # CHANGED: 0 = off, else N consecutive hits
                 advisor: "RewardAdvisor | None" = None,  # CHANGED (2026-10-15): Robometer panel (keys m / p); None = no keys, no panel
                 ctrl=None):                              # CHANGED (2026-11-26): rl/dice/local_ctrl.RobotwinSimArm or None
        assert rot_frame in ("tool", "world")
        self.ctrl = ctrl
        assert warm == wm.n_ctx, f"--warm {warm} must equal the model context n_tokens-1 = {wm.n_ctx}"
        assert 0 <= int(episode) < len(cache), f"--episode {episode} out of range [0, {len(cache)})"
        # CHANGED: `n` walks this ring when given, instead of ep_i+1 over the whole split
        self.ring = None if episodes is None else [int(e) for e in episodes]   # CHANGED: [] now asserts below
        if self.ring is not None:
            assert self.ring, "episodes=[] is not a ring; pass None for the whole split"
            assert len(set(self.ring)) == len(self.ring), f"--episodes has duplicates: {self.ring}"
            for e in self.ring:
                assert 0 <= e < len(cache), f"--episodes entry {e} out of range [0, {len(cache)})"
            assert int(episode) in self.ring, (
                f"--episode {episode} is not in --episodes {self.ring}; pass one of the ring")
        assert auto_advance >= 0, auto_advance
        assert auto_advance == 0 or estimator is not None, "--auto_advance needs the estimator"
        self.est, self.auto_advance = estimator, int(auto_advance)
        self.advisor = advisor          # CHANGED (2026-10-15)
        self.flags: list[str] = []      # CHANGED: reset() -> _estimate() reads it before its own init
        self._est_warned = False        # CHANGED: the old guard scanned self.flags, which never holds it
        self.wm, self.cache, self.out = wm, cache, out_dir
        self.cam = HeadCamera()
        self.ep_i = int(episode)
        self.start_spec = start
        self.warm, self.scale, self.rot_frame, self.show_ref = warm, scale, rot_frame, show_ref
        self._prev_keys: set[str] = set()
        self.ep_id = self._next_ep_id()
        self.reset()

    # -- episode lifecycle ---------------------------------------------------
    def _next_ep_id(self) -> int:
        # CHANGED: count ep{N}_autosave.hdf5 too. The old digits-only filter left an autosave's id
        # unreserved, so the next session restarted at that id and save()'s h5py mode "w" truncated
        # the rescued take. Rescued and deliberate takes now share one monotone id space.
        self.out.mkdir(parents=True, exist_ok=True)
        ids = [int(h) for h in (p.stem[2:].split("_")[0] for p in self.out.glob("ep*.hdf5"))
               if h.isdigit()]
        return max(ids, default=-1) + 1

    def _estimate(self, frame_u8: np.ndarray):
        """CHANGED: swallows every Exception (NOT BaseException: Ctrl-C still stops the session).
        It is called from inside the append block of tick() and the
        buffer rebuild of reset(), which the rest of the file treats as atomic; main()'s
        `except Exception` would then keep the session alive with bpos one row short of
        frames, and the recording would silently pair every later row with the wrong frame."""
        if self.est is None:
            return None
        try:
            return self.est(frame_u8)
        except Exception as e:                       # noqa: BLE001 - a readout must not kill a take
            if not self._est_warned:                 # CHANGED: really once per session, not per frame
                self._est_warned = True
                print(f"[teleop] estimator failed ({type(e).__name__}: {e}); readings become NaN from "
                      f"here on, the takes themselves are unaffected. This is printed once.", flush=True)
            return None

    def bottle_line(self) -> tuple[str, bool]:
        """Status text for the current frame + whether RoboTwin's test passes on it."""
        if self.est is None:
            return "bottle: estimator off (--estimator to enable)", False
        if not self.bpos or self.bpos[-1] is None:
            return "bottle: no reading for this frame", False
        pos, up = self.bpos[-1]
        ok = bottle_ok(pos)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))
        # CHANGED: kept under ~500 px so nothing is clipped off the default 512 px status bar
        z_need = SUCCESS_Z if LIFT_Z is None else LIFT_Z                # CHANGED (2026-10-18): lift-only test needs z only
        need = "" if ok else ("  need " + ",".join(
            (["x"] if LIFT_Z is None and pos[0] >= SUCCESS_X else []) + (["z"] if pos[2] <= z_need else [])))
        hit = "" if self.first_hit_t is None else f"  hit@{self.first_hit_t}"   # == attrs first_hit_frame
        return (f"bottle x{pos[0]:+.3f} z{pos[2]:.3f} t{tilt:.0f}  "
                f"{'SUCCESS' if ok else 'no'}{need}{hit}", ok)

    def _resolve_start(self, actions: np.ndarray) -> int:
        """`auto`: end the warm window on the frame where the gripper is about to close
        (the arm is static there, so 'hold' really holds); else the given frame."""
        w = self.warm
        assert len(actions) >= w + 1, f"episode has {len(actions)} frames, need >= {w + 1}"
        last_ok = len(actions) - w - 1
        if self.start_spec == "auto":
            g = grasp_frame(actions)
            s0 = (g - (w - 1)) if g is not None else 0
            if g is None:
                self.notes.append("auto start: no gripper close in this episode, warm window starts at frame 0")
        else:
            s0 = int(self.start_spec)
        s0c = int(np.clip(s0, 0, last_ok))
        if s0c != s0:
            self.notes.append(f"start {s0} clipped to {s0c} (valid 0..{last_ok})")
        return s0c

    def reset(self) -> None:
        self.notes: list[str] = []
        frames, actions, meta = self.cache.read(self.ep_i)
        s0 = self._resolve_start(actions)
        pre_frames = frames[:s0]            # CHANGED (2026-10-15): the demo's own history before the warm window (Robometer prefix)
        frames, actions = frames[s0:], actions[s0:]
        self.gt_frames, self.gt_actions, self.meta_ep, self.s0 = frames, actions, meta, s0
        w = self.warm
        z = self.wm.encode(frames[:w])
        self.z_ctx = list(z)                                 # the last n_ctx latents
        self.act_ctx = [a.copy() for a in actions[:w]]       # matching raw actions
        self.pose = actions[w - 1].astype(np.float64).copy() # current commanded pose (8,)
        ctrl_ev = ""
        if self.ctrl is not None:      # CHANGED (2026-11-26): the simulator's arm rests at the warm pose; jogs start from it
            self.ctrl.reset(self._to_norm(self.pose))
            ctrl_ev = f" | arm rested {self.ctrl.reset_err_mm:.2f} mm from it ({self.ctrl.settle_steps} steps)"
        self.grip_target = float(self.pose[GRIP])            # nothing pending until `g`
        self.grip_closed_once = bool(np.any(np.diff(actions[:w, GRIP]) < -1e-3))
        self.t = w                                           # index of the next frame to dream
        self.frames = [fr.copy() for fr in frames[:w]]       # real warm frames, then dreams
        self.acts = [a.copy() for a in actions[:w]]
        self.cmds = [a.copy() for a in actions[:w]]          # CHANGED (2026-11-26): the targets sent (the real rows: = /action)
        self.rec = [{"real": True} for _ in range(w)]
        self.cur = frames[w - 1].copy()
        self.seed_base = (self.ep_id * 1_000_003 + self.ep_i * 1009 + s0) * 4096
        self.bpos = [self._estimate(f) for f in self.frames]  # per-frame (pos3, up3) or None
        self.n_hit = 0                                       # consecutive successful frames
        self.first_hit_t: int | None = None                  # raw frame index of the FIRST pass
        for k, pu in enumerate(self.bpos):
            if pu is not None and bottle_ok(pu[0]):
                self.first_hit_t = k
                break
        # CHANGED: a start whose REAL warm frames already pass cannot be auto-advanced -- otherwise
        # N hold ticks bank a "success" containing no teleoperation at all.
        if self.auto_advance and self.first_hit_t is not None and self.first_hit_t < self.warm:
            self.notes.append(f"warm window already passes the bottle test at frame {self.first_hit_t}; "
                              f"--auto_advance will not fire on this start")
        self.dirty = False                                   # dreamed frames not yet saved
        self._update_flags(self.pose)
        self._rm_reset(pre_frames)                           # CHANGED (2026-10-15)
        ring = "" if self.ring is None else f" [{self.ring.index(self.ep_i) + 1}/{len(self.ring)}]"
        self.last_ev = (f"reset: {self.cache.split} ep{self.ep_i}{ring} ({meta['kind']}) "
                        f"frames {s0}..{s0 + w - 1} real{ctrl_ev}")
        for n in self.notes:
            print(f"[teleop] note: {n}", flush=True)

    # CHANGED (2026-10-15): live Robometer panel -------------------------------------------------
    def _rm_reset(self, pre_frames) -> None:
        """A new take: Robometer sees the demo's real history (when --rm_no_history is off) plus the warm window."""
        if self.advisor is not None:
            self.advisor.reset((list(pre_frames) if self.advisor.history else []) + self.frames)

    # CHANGED (2026-11-26): raw ee8 <-> the world model's normalised units (= the simulator's, checked in main), what the controller takes
    def _to_norm(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(raw, np.float64) * self.wm.core.a_scale + self.wm.core.a_offset

    def _from_norm(self, a: np.ndarray) -> np.ndarray:
        return (np.asarray(a, np.float64) - self.wm.core.a_offset) / self.wm.core.a_scale

    def _rm_key(self, key: str) -> str:
        if self.advisor is None:
            return "robometer: not available in this session"
        return self.advisor.toggle() if key == "m" else self.advisor.cycle_prompt()

    def next_episode(self) -> None:
        if self.ring is not None:                       # CHANGED: cycle the pinned starts
            self.ep_i = self.ring[(self.ring.index(self.ep_i) + 1) % len(self.ring)]
        else:
            self.ep_i = (self.ep_i + 1) % len(self.cache)
        self.reset()

    def save(self, suffix: str = "") -> Path:
        path = self.out / f"ep{self.ep_id:03d}{suffix}.hdf5"
        with h5py.File(path, "w") as f:
            f.create_dataset("action", data=np.stack(self.acts).astype(np.float32))
            g = f.create_group("obs")
            gi = g.create_group("images")
            gi.create_dataset(OBS_KEY, data=np.stack(self.frames).astype(np.uint8),
                              chunks=(1, self.wm.res, self.wm.res, 3), compression="gzip")
            f.attrs["action_layout"] = "x y z qw qx qy qz gripper (world frame, left arm)"
            f.attrs["action_mode"] = "ee8"
            # CHANGED (2026-11-26): with a controller /action is the reached pose and /cmd the targets; without, they are equal
            f.create_dataset("cmd", data=np.stack(self.cmds).astype(np.float32))
            f.attrs["action_semantics"] = "achieved_by_local_controller" if self.ctrl is not None else "commanded_drive_target"
            f.attrs["local_ctrl"] = json.dumps(None if self.ctrl is None else {
                "kind": self.ctrl.kind, "reset_err_mm": round(float(self.ctrl.reset_err_mm), 3)})
            if self.est is not None:
                nan3 = np.full(3, np.nan)            # CHANGED: a failed reading is NaN, never a missing row
                while len(self.bpos) < len(self.frames):      # CHANGED: a Ctrl-C between the two
                    self.bpos.append(None)                    # appends must not block the autosave
                assert len(self.bpos) == len(self.frames), (len(self.bpos), len(self.frames))
                f.create_dataset("bottle_pos", data=np.stack([nan3 if b is None else b[0] for b in self.bpos]).astype(np.float32))
                f.create_dataset("bottle_up", data=np.stack([nan3 if b is None else b[1] for b in self.bpos]).astype(np.float32))
                f.attrs["bottle_estimator"] = self.est.ckpt
                f.attrs["success_test"] = success_test_text()          # CHANGED (2026-10-18)
                f.attrs["first_hit_frame"] = -1 if self.first_hit_t is None else self.first_hit_t
            f.attrs["warm_frames"] = self.warm
            # CHANGED: was {"val_episode": ...}; recordings made before 2026-09-17 carry that key
            f.attrs["warm_source"] = json.dumps({"split": self.cache.split, "episode": self.ep_i,
                                                 "start": self.s0, "kind": self.meta_ep["kind"]})
            f.attrs["collector"] = "keyboard_ee8_wm"
            f.attrs["rot_frame"] = self.rot_frame
            f.attrs["seed_base"] = self.seed_base
            f.attrs["meta"] = json.dumps(self.rec)
        self.ep_id += 1
        self.dirty = False
        self.n_hit = 0          # CHANGED: a banked take restarts the auto_advance evidence, so `v`
        return path             # followed by one more key cannot re-fire it on the same take

    # -- key semantics ---------------------------------------------------------
    def _axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(i, j, o) rotation axes in the WORLD frame: pitch-up, yaw-left, roll-plus."""
        if self.rot_frame == "tool":
            R = quat_to_mat(self.pose[3:7])          # columns: tool x (pointing), y (fingers), z
            return -R[:, 1], R[:, 2], R[:, 0]
        return np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])

    def intent(self, keys: set[str]) -> tuple[np.ndarray, np.ndarray]:
        """Held keys -> (unit translation direction, unit rotation axis) in world frame
        (zero vectors when nothing is held). Multiple keys are summed, then normalised."""
        dpos = np.zeros(3)
        for k, v in (("w", (0, 1, 0)), ("s", (0, -1, 0)), ("d", (1, 0, 0)), ("a", (-1, 0, 0)),
                     ("r", (0, 0, 1)), ("f", (0, 0, -1))):
            if k in keys:
                dpos += np.array(v, float)
        pitch_up, yaw_left, roll_plus = self._axes()
        drot = np.zeros(3)
        for k, v in (("i", pitch_up), ("k", -pitch_up), ("j", yaw_left), ("l", -yaw_left),
                     ("o", roll_plus), ("u", -roll_plus)):
            if k in keys:
                drot += v
        if np.linalg.norm(dpos) > 0:
            dpos /= np.linalg.norm(dpos)
        if np.linalg.norm(drot) > 0:
            drot /= np.linalg.norm(drot)
        return dpos, drot

    def step_sizes(self) -> tuple[float, float]:
        return (min(JOG_MM * self.scale, JOG_CAP_MM) / 1000.0,
                math.radians(min(JOG_DEG * self.scale, JOG_CAP_DEG)))

    def _update_flags(self, pose: np.ndarray) -> None:
        """Status flags derived from the pose itself (never stale): position pinned at the
        training range, any action dim outside the training range (|a_norm| > 1), and a
        gripper re-open, which the data contains only in near-miss episodes (CHANGED 2026-09-28)."""
        f = []
        lo, hi = pose[:3] <= self.wm.a_min[:3] + 1e-9, pose[:3] >= self.wm.a_max[:3] - 1e-9
        if lo.any() or hi.any():
            f.append("AT LIMIT " + "".join(f"{AXIS_NAMES[k]}{'-' if lo[k] else '+'}" for k in range(3) if lo[k] or hi[k]))
        ood = [AXIS_NAMES[k] for k in range(3, ACTION_DIM) if pose[k] < self.wm.a_min[k] - 1e-6 or pose[k] > self.wm.a_max[k] + 1e-6]
        if ood:
            f.append("OOD " + ",".join(ood))
        if self.grip_target > pose[GRIP] + 1e-6:
            f.append("GRIP RE-OPEN: near-miss only")      # CHANGED (2026-09-28): was "not in data"
        self.flags = f

    def release(self) -> None:
        """Forget the held keys WITHOUT advancing time (re-arms edge-triggered keys)."""
        self._prev_keys = set()

    # -- one tick ------------------------------------------------------------
    def tick(self, keys) -> str:
        keys = {k.lower() if len(k) == 1 else k for k in keys if isinstance(k, str)}
        pressed = keys - self._prev_keys
        self._prev_keys = keys

        if "q" in pressed:
            return "quit"
        # CHANGED: `v` now outranks the two reset keys. tick() returns at the FIRST match and the key
        # reader batches presses that land inside one ~100 ms dreaming tick, so the intended `v` then
        # `n` could arrive as {v, n} and skip the save entirely. Saving first only costs one extra `n`.
        if "v" in pressed:
            # CHANGED: refuse a save that would add ZERO new rows -- `v` on a start you only
            # looked at otherwise writes a 9-row all-real "demo". It does NOT cover the superset
            # case: save() keeps the buffer, so v -> drive one more step -> v writes a second file
            # containing the first one's rows plus the new ones, same warm_source and seed_base.
            # Press n or x right after v. (Measured: ep000 12 rows is a bit-identical prefix of
            # ep001 14 rows.)
            if not self.dirty:
                return "REFUSED: nothing new to save (drive first, or n for the next start)"
            return f"saved {self.save()}"
        if "x" in pressed or "Key.esc" in pressed:
            self.reset()                            # x stays the explicit "scrap this take" key
            return "reset"
        if "n" in pressed:
            # CHANGED: `n` means "move on", never "throw away". Advancing used to rebuild the
            # buffer and drop unsaved dreams with no prompt; with a pinned ring it is pressed
            # once per start, so refuse instead. Nothing is written and nothing is lost: press
            # v to keep the take, or x to scrap it deliberately.
            if self.dirty:
                return f"REFUSED: {len(self.frames) - self.warm} unsaved dreamed frames -- v to save, x to scrap"
            self.next_episode()
            return "reset (next episode)"
        if "[" in pressed:
            self.scale = max(0.25, self.scale * 0.7)
            return f"scale {self.scale:.2f}"
        if "]" in pressed:
            self.scale = min(2.0, self.scale * 1.4)
            return f"scale {self.scale:.2f}"
        if "m" in pressed:                      # CHANGED (2026-10-15): Robometer panel on / off (needs the server)
            return self._rm_key("m")
        if "p" in pressed:                      # CHANGED (2026-10-15): next Robometer prompt of this task
            return self._rm_key("p")
        if "g" in pressed:
            self.grip_target = 0.0 if self.grip_target > 0.5 else 1.0

        dpos, drot = self.intent(keys)
        moving = np.linalg.norm(dpos) > 0 or np.linalg.norm(drot) > 0
        grip_pending = abs(self.grip_target - self.pose[GRIP]) > 1e-6
        if not (moving or grip_pending or "." in keys):
            return "idle"

        # build the next command
        step_m, step_r = self.step_sizes()
        pose = self.pose.copy()
        if np.linalg.norm(dpos) > 0:
            pose[:3] = np.clip(pose[:3] + dpos * step_m, self.wm.a_min[:3], self.wm.a_max[:3])
        if np.linalg.norm(drot) > 0:
            pose[3:7] = rotate_world(pose[3:7], drot * step_r)
        d = np.clip(self.grip_target - pose[GRIP], -GRIP_STEP, GRIP_STEP)
        pose[GRIP] = float(np.clip(pose[GRIP] + d, 0.0, 1.0))
        cmd = pose.copy()              # CHANGED (2026-11-26): the target; with a controller the WM gets the pose the arm reaches
        if self.ctrl is not None:
            pose = self._from_norm(self.ctrl.step(self._to_norm(cmd)))
            if float(np.dot(pose[3:7], self.pose[3:7])) < 0:     # keep the quaternion on the side of the previous pose
                pose[3:7] = -pose[3:7]
            pose[GRIP] = cmd[GRIP]
        self._update_flags(cmd)
        if self.ctrl is not None and np.linalg.norm(cmd[:3] - pose[:3]) > 1e-3:   # CHANGED (2026-11-26)
            self.flags.append(f"{1000 * float(np.linalg.norm(cmd[:3] - pose[:3])):.1f} mm BEHIND")

        # dream one step
        seed = self.seed_base + len(self.frames)
        z_ctx = torch.stack(self.z_ctx[-self.wm.n_ctx:])
        acts = np.stack(self.act_ctx[-self.wm.n_ctx:] + [pose.astype(np.float32)])
        z_new = self.wm.step(z_ctx, acts, seed=seed)
        self.cur = self.wm.decode(z_new, seed=seed)
        self.z_ctx.append(z_new)
        self.act_ctx.append(pose.astype(np.float32))
        del self.z_ctx[:-self.wm.n_ctx], self.act_ctx[:-self.wm.n_ctx]
        self.pose = pose
        self.frames.append(self.cur.copy())
        if self.advisor is not None:           # CHANGED (2026-10-15)
            self.advisor.push(self.cur)
        self.acts.append(pose.astype(np.float32))
        self.cmds.append(cmd.astype(np.float32))              # CHANGED (2026-11-26)
        self.rec.append({"real": False, "keys": sorted(k for k in keys if len(k) == 1), "scale": round(self.scale, 3),
                         "grip_target": self.grip_target, "flags": list(self.flags), "seed": seed})
        self.bpos.append(self._estimate(self.cur))
        if self.bpos[-1] is not None and bottle_ok(self.bpos[-1][0]):
            self.n_hit += 1
            if self.first_hit_t is None:
                self.first_hit_t = len(self.frames) - 1
        else:
            self.n_hit = 0
        self.t += 1
        self.dirty = True
        # CHANGED: --auto_advance N -> after N CONSECUTIVE frames that pass the test, save this
        # take and move to the next start. Refuses unless the first pass is in
        # the DREAM (not already true in the real warm window), so it can never bank a take that
        # contains no teleoperation. N >= 2 is enforced in main(). The save goes through the same
        # save() as `v`, so it can never overwrite a recording.
        if (self.auto_advance and self.n_hit >= self.auto_advance
                and self.first_hit_t is not None and self.first_hit_t >= self.warm):
            n_hit, path = self.n_hit, self.save()
            self.next_episode()
            return f"step -> AUTO: {n_hit} consecutive hits, saved {path.name}, next start"
        return "step"

    # -- display -------------------------------------------------------------
    def _draw_ee(self, img: np.ndarray, S: int) -> None:
        """Marker at the commanded position + the CURRENT key axes from the wrist:
        i (pitch up) green, j (yaw left) blue, o (roll +) red. The 320x180 camera image
        was squeezed to SxS, so u and v are scaled separately."""
        p = self.pose[:3]
        uv, z = self.cam.project(p)
        if z <= 0:
            return
        to_px = lambda uv_: (int(round(uv_[0] / self.cam.w * S)), int(round(uv_[1] / self.cam.h * S)))
        c = to_px(uv)
        for ax, col, name in zip(self._axes(), ((0, 200, 0), (0, 90, 255), (255, 0, 0)), ("i", "j", "o")):
            uv2, z2 = self.cam.project(p + 0.05 * ax)
            if z2 > 0:
                e = to_px(uv2)
                cv2.line(img, c, e, col, 2)
                cv2.putText(img, name, (e[0] + 3, e[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.circle(img, c, 8, (255, 255, 255), 2)

    def _draw_bottle(self, img: np.ndarray, S: int) -> None:                    # CHANGED
        """Draw the ESTIMATOR's reading on the picture: a cross at the predicted functional
        point 0, a 10 cm stick along its predicted long axis, and -- while the test fails --
        a hollow ring at the point the same reading would have to reach for RoboTwin's
        check_success (x < SUCCESS_X and z > SUCCESS_Z), so "need x,z" on the status bar
        becomes a visible distance. Green once the test passes, amber otherwise.

        This is the same reading the status bar prints and the same one --auto_advance acts
        on, drawn rather than re-derived. BottlePose READS THE PICTURE, so in a dream it
        reports where the world model drew the bottle, not where physics would put it."""
        if not self.bpos or self.bpos[-1] is None:
            return
        pos, up = self.bpos[-1]
        uv, z = self.cam.project(pos)
        if z <= 0:
            return
        to_px = lambda uv_: (int(round(uv_[0] / self.cam.w * S)), int(round(uv_[1] / self.cam.h * S)))
        ok = bottle_ok(pos)
        col = (80, 255, 80) if ok else (255, 190, 60)        # RGB: render() converts at the end
        c = to_px(uv)
        uv2, z2 = self.cam.project(pos + 0.10 * up)
        if z2 > 0:
            cv2.line(img, c, to_px(uv2), col, 2)
        cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, 16, 2)
        if not ok:
            goal = (np.array([min(pos[0], SUCCESS_X), pos[1], max(pos[2], SUCCESS_Z)]) if LIFT_Z is None
                    else np.array([pos[0], pos[1], max(pos[2], LIFT_Z)]))   # CHANGED (2026-10-18): straight up
            uv3, z3 = self.cam.project(goal)
            if z3 > 0:
                g = to_px(uv3)
                cv2.line(img, c, g, col, 1)
                cv2.circle(img, g, 6, col, 1)
        cv2.putText(img, "est", (c[0] + 9, c[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    def render(self, size: int = 512) -> np.ndarray:
        S = size
        dream = cv2.resize(self.cur, (S, S), interpolation=cv2.INTER_NEAREST)
        self._draw_bottle(dream, S)      # CHANGED: estimator reading, under the EE marker
        self._draw_ee(dream, S)
        PAD = 26
        left = cv2.copyMakeBorder(dream, PAD, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        n_dream = self.t - self.warm
        cv2.putText(left, f"WORLD MODEL  frame {self.s0 + self.t - 1}  {'REAL' if n_dream <= 0 else f'DREAM +{n_dream}'}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        strip = left
        if self.show_ref:
            t_gt = min(self.t - 1, len(self.gt_frames) - 1)
            gt = cv2.resize(self.gt_frames[t_gt], (S, S), interpolation=cv2.INTER_NEAREST)
            right = cv2.copyMakeBorder(gt, PAD, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(right, f"demo frame {t_gt + self.s0}  (debug reference)", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            strip = np.hstack([left, right])
        bar = np.full((108, strip.shape[1], 3), 32, np.uint8)
        x, y, z = self.pose[:3]
        step_m, step_r = self.step_sizes()
        flags = "  ".join(self.flags)
        cv2.putText(bar, f"{self.cache.split} ep{self.ep_i} {self.meta_ep['kind']}  rec ep{self.ep_id:03d}{'*' if self.dirty else ''}  "
                         f"pos {x:+.3f} {y:+.3f} {z:+.3f} m  {flags}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245) if not flags else (80, 200, 255), 1)
        cv2.putText(bar, f"grip {self.pose[GRIP]:.2f}->{self.grip_target:.2f}   jog {step_m * 1000:.1f}mm/"   # CHANGED (2026-09-28): .0f -> .1f
                         f"{math.degrees(step_r):.1f}deg   rot={self.rot_frame}   {self.last_ev[:70]}",
                    (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 230, 200), 1)
        btxt, bok = self.bottle_line()          # CHANGED: live RoboTwin success readout
        cv2.putText(bar, btxt, (6, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (80, 255, 80) if bok else (245, 245, 245), 2 if bok else 1)
        for i, line in enumerate(HELP_LINES):
            cv2.putText(bar, line, (6, 78 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)
        out = cv2.cvtColor(np.vstack([strip, bar]), cv2.COLOR_RGB2BGR)
        panel = None if self.advisor is None else self.advisor.panel(out.shape[0])      # CHANGED (2026-10-15): None while off
        return out if panel is None else np.hstack([out, panel])


# ----------------------------------------------------------------------------
def parse_script(s: str) -> list[set[str]]:
    """'r*5 G .*8 uij*24' -> one key-set per tick. A token is the keys held together
    ('uij' = chord), '.' = hold, 'G' = gripper toggle, 'X' = reset, 'N' = next episode,
    'V' = save; '*N' repeats the token."""
    ticks = []
    for tok in s.split():
        rep = 1
        if "*" in tok:
            tok, n = tok.split("*")
            rep = int(n)
        keys = {{"G": "g", "X": "x", "N": "n", "V": "v", "M": "m", "P": "p"}.get(ch, ch) for ch in tok}   # CHANGED: M / P = the Robometer keys
        ticks += [set(keys) for _ in range(rep)]
    return ticks


def make_key_reader():
    """pynput-backed reader (yixuan_utilities.KeyReader) with two fixes for teleop use:
    keys are stored lower-cased on press AND release (with Shift held pynput reports 'W',
    and a release after Shift is let go reports 'w' -- the raw reader would keep 'W' held
    forever), and presses are queued so a tap shorter than one dream step is not lost."""
    from pynput import keyboard
    from yixuan_utilities.keyboard_utils import KeyReader

    class QueuedKeyReader(KeyReader):
        def __init__(self):
            self.queued: set[str] = set()
            super().__init__()

        @staticmethod
        def _name(key) -> str | None:
            """'w' for character keys (lower-cased), 'Key.esc' for special keys, None for
            key codes without a character (media keys, dead keys) so they are ignored."""
            ch = getattr(key, "char", None)
            if isinstance(ch, str):
                return ch.lower()
            return str(key) if isinstance(key, keyboard.Key) else None

        def _on_press(self, key) -> None:
            n = self._name(key)
            if n is not None:
                self.pressed.add(n)
                self.queued.add(n)

        def _on_release(self, key) -> None:
            n = self._name(key)
            if n is not None:
                self.pressed.discard(n)

        def read(self) -> list[str]:
            keys = self.pressed | self.queued
            self.queued = set()
            return list(keys)

    return QueuedKeyReader()


def selftest() -> int:
    """Pure-math checks, no GPU: quaternion algebra, sign continuity, key semantics."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.normal(size=4); a /= np.linalg.norm(a)
        b = rng.normal(size=4); b /= np.linalg.norm(b)
        assert np.allclose(quat_to_mat(quat_mul(a, b)), quat_to_mat(a) @ quat_to_mat(b), atol=1e-9)
        rv = rng.normal(size=3) * 0.3
        R = quat_to_mat(quat_from_rotvec(rv))
        th = np.linalg.norm(rv)
        assert abs(math.degrees(math.acos((np.trace(R) - 1) / 2)) - math.degrees(th)) < 1e-6
        q2 = rotate_world(a, rv)
        assert np.allclose(quat_to_mat(q2), R @ quat_to_mat(a), atol=1e-9) and np.dot(q2, a) >= 0
    # home pose of the data: q = (0.70, 0, 0, 0.714) -> tool x = world +y, y = -x, z = +z
    home = np.array([0.7000004, 0.0, 0.0, 0.7141425])
    R = quat_to_mat(home)
    assert np.allclose(R[:, 0], [0, 1, 0], atol=0.03) and np.allclose(R[:, 1], [-1, 0, 0], atol=0.03)
    # key semantics at home: 'i' pitches the pointing axis UP, 'j' yaws it LEFT (-x)
    ses = Session.__new__(Session)
    ses.pose = np.concatenate([[0, 0, 0], home, [1.0]]); ses.rot_frame = "tool"
    for key, expect in (("i", [0, 0, 1]), ("k", [0, 0, -1]), ("j", [-1, 0, 0]), ("l", [1, 0, 0])):
        _, ax = ses.intent({key})
        Rn = quat_to_mat(rotate_world(home, ax * math.radians(30)))
        nose_change = Rn[:, 0] - R[:, 0]
        assert np.dot(nose_change, expect) > 0.4, (key, nose_change)
    _, ax = ses.intent({"o"})
    assert np.allclose(ax, R[:, 0], atol=1e-9)        # roll = about the pointing axis
    # the expert lift axis is the chord u+i+j (tool-frame ~(-0.55, -0.62, +0.56))
    _, ax = ses.intent({"u", "i", "j"})
    ax_tool = R.T @ ax
    assert np.dot(ax_tool, np.array([-0.55, -0.62, 0.56]) / np.linalg.norm([-0.55, -0.62, 0.56])) > 0.99, ax_tool
    # the gizmo draws exactly the axes the keys use, in both frames
    assert all(np.allclose(ses._axes()[k], ses.intent({key})[1]) for k, key in enumerate("ijo"))
    ses.rot_frame = "world"
    assert np.allclose(ses.intent({"i"})[1], [1, 0, 0]) and np.allclose(ses.intent({"j"})[1], [0, 0, 1])
    assert all(np.allclose(ses._axes()[k], ses.intent({key})[1]) for k, key in enumerate("ijo"))
    # translation keys: identity mapping to world axes, chords normalised
    d, _ = ses.intent({"w", "d"})
    assert np.allclose(d, [1 / math.sqrt(2), 1 / math.sqrt(2), 0])
    assert parse_script("r*2 G uij .") == [{"r"}, {"r"}, {"g"}, {"u", "i", "j"}, {"."}]
    # tick() must ignore non-string keys (pynput KeyCode with char None) and lower-case
    assert {k.lower() if len(k) == 1 else k for k in [None, "W", "Key.esc"] if isinstance(k, str)} == {"w", "Key.esc"}
    print("selftest OK")
    return 0


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # CHANGED (2026-09-28): slow-data defaults; the previous ones were
    #   --ckpt outputs/robotwin_wm/ee8/adjust_bottle_default/wm_nm164k.ckpt  --run_cfg outputs/robotwin_wm/ee8/stage2_ee8_150k_wrap
    #   --data data/robotwin/ab_ee8_leftcoke  --out outputs/robotwin_wm/ee8/teleop
    # CHANGED (2026-10-17): default WM = the roll-ft WM adjust_bottle_wm.ckpt (was wm_slow_s2_130k_s3_70k.ckpt; same run_cfg)
    ap.add_argument("--ckpt", default=str(REPO / "outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/adjust_bottle_wm.ckpt"))
    ap.add_argument("--run_cfg", default=str(REPO / "outputs/robotwin_wm/ee8_slow_s20260924/stage2_130k_wrap"),
                    help="STAGE-2 run dir (or its config.yaml) that defines the architecture; NOT the stage-3 run")
    ap.add_argument("--data", default=str(REPO / "data/robotwin/ab_ee8_slow_s20260924"))
    ap.add_argument("--out", default=str(REPO / "outputs/robotwin_wm/ee8_slow_s20260924/teleop"))
    ap.add_argument("--split", default="val", choices=("val", "train"),   # CHANGED: was val-only
                    help="cache split the warm start comes from; --episode indexes WITHIN it")
    ap.add_argument("--episode", type=int, default=None,   # CHANGED: None -> 1, or ring[0] with --episodes
                    help="LOCAL index of the warm-start episode inside --split "
                         "(val: 1 = first plain_success; train: the cache_ep of a selection.json row)")
    ap.add_argument("--episodes", default=None,      # CHANGED: fixed ring so `n` walks the BC starts
                    help="comma-separated LOCAL indices; `n` cycles exactly these "
                         "(e.g. the 25 cache_ep of data/dice/robotwin_slow_bottle30_diverse/selection.json "
                         "in collect/run_teleop_slow25.sh). "   # CHANGED (2026-09-28)
                         "--episode must be one of them; default: `n` walks the whole split")
    ap.add_argument("--warm", type=int, default=9, help="must equal the model's n_tokens-1 (9)")
    ap.add_argument("--start", default=None,      # CHANGED: None = "not given"; resolved in main()
                    help="demo frame at which the 9-frame warm window begins; 'auto' (the default when "
                         "--episodes is NOT used) ends the window at the grasp point. With --episodes it "
                         "must be given explicitly: 'auto' and 0 pick different start states and the "
                         "difference is invisible until the recordings are read back")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rot_frame", choices=("tool", "world"), default="tool")
    ap.add_argument("--show_ref", action="store_true", help="debug: also show the demo frame at the same index")
    ap.add_argument("--fast_attn", action="store_true", help="allow the EFFICIENT attention kernel (not bit-reproducible)")
    ap.add_argument("--script", default=None,
                    help="headless: space-separated tokens, one tick each (see parse_script); writes a PNG strip, "
                         "a JSON summary and the hdf5, then exits")
    ap.add_argument("--script_out", default="/tmp/teleop_ee8_script.png")
    ap.add_argument("--estimator", default=str(REPO / DEFAULT_ESTIMATOR),   # CHANGED
                    help="bottle-pose estimator checkpoint; '' disables the live readout")
    ap.add_argument("--auto_advance", type=int, default=0,                  # CHANGED
                    help="after N CONSECUTIVE dreamed frames that pass RoboTwin's test, save the take "
                         "and go to the next start (0 = off, else >= 2; 3 is a sensible value). Never "
                         "fires on a start whose real warm window already passes.")
    ap.add_argument("--lift_z", type=float, default=None,               # CHANGED (2026-10-18)
                    help="lift-only success: the bottle test (status bar, --auto_advance, first_hit_frame) becomes estimated "
                         "z > LIFT_Z with no x condition (the bottle rests at z ~0.774); default: RoboTwin's x < -0.15 and z > 0.9")
    # CHANGED (2026-10-15): live Robometer panel (rl/reward/teleop_advisor.py; server: collect/run_robometer_server.sh)
    ap.add_argument("--robometer", action="store_true", help="start with the Robometer panel ON (refuses to start if the server is not up); "
                    "without it the panel is off and `m` tries to connect when pressed")
    ap.add_argument("--rm_sock", default=DEFAULT_SOCKET, help="unix socket of the Robometer server")
    ap.add_argument("--rm_prompt", default=None, help="free-text instruction; becomes the first prompt (p steps through the task's own)")
    ap.add_argument("--rm_every", type=int, default=2, help="score a prefix every N frames (the newest first, older ones back-filled)")
    ap.add_argument("--rm_window", type=int, default=16, help="frames per query, spread uniformly over the take's prefix")
    ap.add_argument("--rm_threshold", type=float, default=0.5, help="success probability at which the panel flags SUCCESS")
    ap.add_argument("--rm_no_history", action="store_true", help="score only from the warm window on (default: the demo's real frames before it count)")
    ap.add_argument("--selftest", action="store_true", help="run the CPU-only math/key checks and exit")
    # CHANGED (2026-11-26): the local controller (module text)
    ap.add_argument("--local_ctrl", default="robotwin_sim", choices=("robotwin_sim", "none"),
                    help="robotwin_sim: the simulator's arm executes each target, the WM gets what it reaches; none: target = reached")
    ap.add_argument("--sim_python", default=os.environ.get("ROBOTWIN_SIM_PYTHON"), help="the RoboTwin simulator's python")
    ap.add_argument("--sim_repo", default=os.environ.get("ROBOTWIN_SIM_REPO"), help="the simulator code tree (holds sim/robotwin)")
    ap.add_argument("--robotwin_root", default=os.environ.get("ROBOTWIN_ROOT"), help="the RoboTwin 2.0 tree")
    return ap.parse_args()


def build_ctrl(a, wm: "DreamModel"):
    """CHANGED (2026-11-26): --local_ctrl -> rl/dice/local_ctrl.RobotwinSimArm (the bottle RL env's controller) or None. Its child
    works in the simulator's normalised units, so the world model's action affine must be the simulator's (specs/ab.json)."""
    if a.local_ctrl == "none":
        return None
    miss = [k for k in ("sim_python", "sim_repo", "robotwin_root") if not getattr(a, k)]
    if miss:
        raise SystemExit(f"[teleop] --local_ctrl robotwin_sim needs {', '.join('--' + k for k in miss)} (or ROBOTWIN_SIM_PYTHON / "
                         f"ROBOTWIN_SIM_REPO / ROBOTWIN_ROOT); --local_ctrl none = no controller")
    sp = json.load(open(Path(a.sim_repo) / "sim/robotwin/specs/ab.json"))
    if not (np.allclose(wm.core.a_scale, sp["affine_scale"]) and np.allclose(wm.core.a_offset, sp["affine_offset"])):
        raise SystemExit(f"[teleop] {a.ckpt}: its action affine is not the simulator's (sim/robotwin/specs/ab.json); "
                         f"the controller cannot drive it (--local_ctrl none to run without)")
    from rl.dice.local_ctrl import RobotwinSimArm
    ctrl = RobotwinSimArm(a.sim_python, a.sim_repo, a.robotwin_root)
    print(f"[teleop] local controller: {ctrl.kind} (simulator {a.sim_repo})", flush=True)
    return ctrl


def main() -> int:
    a = parse()
    if a.selftest:
        return selftest()
    # cheap validation before the checkpoint load
    cache = SplitCache(Path(a.data), a.split)
    # CHANGED: parse + fully validate the ring BEFORE the checkpoint load (this block's stated job)
    ring = None
    if a.episodes is not None:
        ring = [int(t) for t in a.episodes.replace(",", " ").split()]
        assert ring, f"--episodes {a.episodes!r} parsed to an empty list"
        assert len(set(ring)) == len(ring), f"--episodes has duplicates: {ring}"
        for e in ring:
            assert 0 <= e < len(cache), f"--episodes entry {e} out of range [0, {len(cache)})"
        if a.episode is None:
            a.episode = ring[0]       # CHANGED: start at the head of the ring instead of aborting on the default
        assert a.episode in ring, f"--episode {a.episode} is not in --episodes {ring}"
    elif a.episode is None:
        a.episode = 1                 # the historical default
    assert 0 <= a.episode < len(cache), f"--episode {a.episode} out of range [0, {len(cache)})"
    # CHANGED (blocking fix): with a pinned ring, --start "auto" lands the warm window at the grasp
    # point (s0 = grasp-8), NOT at frames 0..8 -- which is what rl/dice/robotwin_wm_wrapper.py resets
    # the BC env to. Both are legitimate; silently picking one is not. Refuse instead of degrading.
    if (ring is not None or a.split == "train") and a.start is None:
        raise SystemExit(
            "--split train / --episodes drives BC starts, so --start must be explicit:\n"
            "  --start 0     warm window = frames 0..8, i.e. the state RoboTwinWMWrapper.reset()\n"
            "                produces  <- use this to collect demos for BC\n"
            "  --start auto  warm window ends at the gripper-close frame (the old default; the arm is\n"
            "                static there, so `.` really holds)")
    if a.auto_advance and not a.estimator:
        raise SystemExit("--auto_advance needs the estimator; drop --auto_advance or pass --estimator")
    global LIFT_Z                                                       # CHANGED (2026-10-18)
    LIFT_Z = a.lift_z
    # CHANGED: >= 2, not >= 1. The estimator does produce isolated false positives on dream frames
    # (3 of them at z>0.9 in dream_eval.npz), and --auto_advance 1 would bank a take on one of them.
    if a.auto_advance and a.auto_advance < 2:
        raise SystemExit(f"--auto_advance {a.auto_advance} must be 0 (off) or >= 2; a single frame is "
                         f"not enough evidence (3 is a sensible value)")
    if a.estimator and not os.path.exists(a.estimator):
        # CHANGED: degrade, do not refuse. The default lives under outputs/, which is gitignored, so a
        # fresh checkout has no estimator -- but teleoperation is this tool's job, the readout is a bonus.
        if a.auto_advance:
            raise SystemExit(f"--estimator {a.estimator} does not exist, and --auto_advance needs it")
        print(f"[teleop] no estimator at {a.estimator} -- running without the bottle readout "
              f"(pass --estimator '' to silence this)", flush=True)
        a.estimator = ""
    start = "auto" if a.start is None else a.start
    assert start == "auto" or start.lstrip("-").isdigit(), \
        f"--start {start!r} must be 'auto' or an integer frame index"   # CHANGED: was int()d after the ckpt load
    ticks = parse_script(a.script) if a.script else None
    assert ticks is None or len(ticks) > 0, "--script is empty"
    est = BottlePose(a.estimator, a.device) if a.estimator else None   # CHANGED: before the 383 MB WM load
    adv = RewardAdvisor("robotwin_adjust_bottle", a.rm_sock, a.rm_prompt, a.rm_window, a.rm_every, a.rm_threshold,
                        history=not a.rm_no_history)           # CHANGED (2026-10-15): inert until `m` / --robometer
    if a.robometer:
        print(f"[teleop] {adv.toggle()}", flush=True)
        if not adv.enabled:
            raise SystemExit("--robometer needs the server: bash collect/run_robometer_server.sh (or drop the flag and press m later)")
    wm = DreamModel(a.ckpt, a.run_cfg, a.device, deterministic=not a.fast_attn)
    ctrl = build_ctrl(a, wm)            # CHANGED (2026-11-26)
    try:
        return _run(a, wm, cache, ring, start, ticks, est, adv, ctrl)
    finally:
        if ctrl is not None:
            ctrl.close()


def _run(a, wm, cache, ring, start, ticks, est, adv, ctrl) -> int:
    """CHANGED (2026-11-26): main()'s body after the model, panel and controller are built (so the controller is always closed)."""
    ses = Session(wm, cache, Path(a.out), episode=a.episode, start=start, warm=a.warm, scale=a.scale,
                  rot_frame=a.rot_frame, show_ref=a.show_ref or bool(a.script), episodes=ring,
                  estimator=est, auto_advance=a.auto_advance, advisor=adv, ctrl=ctrl)
    print(f"[teleop] ckpt={a.ckpt}\n[teleop] n_ctx={wm.n_ctx}  warm={a.warm}  "
          f"{a.split} episodes={len(cache)}"
          f"{'' if ring is None else f'  ring={len(ring)} starts'}  "
          f"{ses.last_ev}\n[teleop] bottle test: {success_test_text()}"   # CHANGED (2026-10-18)
          f"{'  -- estimator OFF, no readout' if est is None else f'  [{Path(est.ckpt).name} epoch {est.epoch}]'}"
          f"{'' if not a.auto_advance else f'  auto_advance={a.auto_advance}'}"
          f"\n[teleop] {HELP}\n[teleop] Robometer panel: m on/off, p next prompt (server: bash collect/run_robometer_server.sh; "
          f"{len(adv.prompts)} prompts for this task)")

    if ticks is not None:
        tiles, log, t0 = [], [], time.perf_counter()
        for i, keys in enumerate(ticks):
            t1 = time.perf_counter()
            ev = ses.tick(keys)
            ses.release()              # re-arm edge-triggered keys without advancing time
            log.append({"tick": i, "keys": sorted(keys), "event": ev, "ms": round((time.perf_counter() - t1) * 1000, 1),
                        "pose": [round(float(v), 5) for v in ses.pose], "flags": list(ses.flags),
                        # CHANGED: bpos[-1] is None whenever _estimate swallowed a failure; the old
                        # code indexed it and died AFTER the frames were dreamed, losing the whole take
                        "bottle": None if (ses.est is None or not ses.bpos or ses.bpos[-1] is None) else
                                  [round(float(v), 4) for v in ses.bpos[-1][0]] + [bottle_ok(ses.bpos[-1][0])]})
            if ev not in ("idle", "step"):
                print(f"  tick {i} {''.join(sorted(keys))!r} -> {ev}")
            if adv.enabled:                                   # CHANGED (2026-10-15): every strip tile shows its own scores
                adv.wait_idle(120.0)
            tiles.append(cv2.resize(ses.render(256), None, fx=0.75, fy=0.75))
        dt = (time.perf_counter() - t0) / max(1, len(ticks))
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        w = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        cv2.imwrite(a.script_out, np.vstack(rows))
        p = ses.save() if ses.dirty else None    # CHANGED: was unconditional -> wrote 9-row all-real "demos"
        summary = {"script": a.script, "ticks": log, "ms_per_tick": round(dt * 1000, 1), "hdf5": str(p),
                   "n_dreamed": ses.t - ses.warm, "seed_base": ses.seed_base,
                   "warm_source": {"split": cache.split, "episode": ses.ep_i, "start": ses.s0,
                                   "kind": ses.meta_ep["kind"]},
                   "pose_start": [float(v) for v in ses.gt_actions[a.warm - 1]],
                   "pose_end": [float(v) for v in ses.pose],
                   "robometer": adv.dump() if adv.enabled else None}   # CHANGED (2026-10-15)
        json.dump(summary, open(os.path.splitext(a.script_out)[0] + ".json", "w"), indent=1)
        print(f"[script] {len(ticks)} ticks -> {ses.t - ses.warm} dreamed frames, {dt * 1000:.0f} ms/tick, "
              f"wrote {a.script_out} (+.json) and {p}")
        adv.close()                                           # CHANGED (2026-10-15)
        return 0

    reader = make_key_reader()
    win = "RoboTwin ee8 WM teleop"
    try:
        while True:
            try:
                ev = ses.tick(reader.read())
            except Exception as e:                       # keep the session alive; the frames are intact
                ev = f"ERROR {type(e).__name__}: {e}"
            if ev == "quit":
                break
            if ev not in ("idle", "step"):
                ses.last_ev = ev
                print(f"[teleop] {ev}", flush=True)
            cv2.imshow(win, ses.render())
            cv2.waitKey(1)
            if ev == "idle":
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        if ses.dirty and ses.t > ses.warm:
            print(f"[teleop] unsaved dreamed frames -> {ses.save('_autosave')}", flush=True)
        cv2.destroyAllWindows()
        adv.close()                                       # CHANGED (2026-10-15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
