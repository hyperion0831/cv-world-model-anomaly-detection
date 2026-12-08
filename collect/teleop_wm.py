"""Keyboard-teleoperated demonstration collection inside the world model.

    python -m collect.teleop_wm --task medium --operator <name>

WHY
  Demonstrations are recorded in the SAME domain the BC policy is trained and finetuned
  in -- the world model. The MuJoCo collection stack (collect_cpu/) is deleted; MuJoCo is
  never used to collect trajectories again.

START BANK (CHANGED 2026-09-27, user: "mujoco iws rl永远使用固定起点 ... 唯一路径")
  Every task starts from its START BANK (env/start_bank.py): the recorded warmup windows the
  RL env resets from, so the demos, the RL finetune and the WM evaluation share one fixed set
  of starts. Saves walk a seeded permutation of the bank so a batch of len(bank) episodes
  covers each start once; ESC re-arms the SAME start (only a successful save advances). The
  draw goes into the summary as ``start_bank_draw`` (bank index + the draw's start pose).
  Re-running with ``--seed`` of an earlier session resumes that permutation right after its
  last saved episode. The goal is the bank's fixed base goal.
  A NEW sim task therefore needs its bank first: sample a reset set around the task's start
  (``python -m env.reset_sets sample ...``), bake it once in MuJoCo
  (``python -m env.start_bank from-reset-set --reset_set <json> --out <dir>``), add the
  TASKS entry. The former live-noise path (a fresh MuJoCo-rendered draw per reset,
  ``--start_*_noise`` / ``--goal_*_noise``) was deleted with the env's reset_set path.
  The recorded frames are CLEAN (no goal outline); the per-episode goal is in the summary
  and ``rl/dice/convert.py --draw_goal`` bakes it into the training frames.

WORKSPACE BOX (CHANGED, ADDED 2026-09-26)
  The dream env clips every command to its model's box before the world model sees it
  (env/reach_clip.py, always on: the collector controller's box for the sim model, the [-1, 1]
  training range for the real model), and the jog target is held at the box too. The recorded
  ``action`` is therefore what the arm can actually reach, as in MuJoCo.

CONTROLS (pynput listens globally; any window may have focus)
    w a s d    left pusher: screen up / left / down / right
    i j k l    right pusher: screen up / left / down / right
    ESC        discard the current recording, reset the dream to the initial state
    q          quit

  Recording starts AUTOMATICALLY at the first WM step after every reset. The episode
  auto-saves as a SUCCESS the moment the CV-labelled pose is within --pos_tol (2 px) and
  --ang_tol (5 deg) of the goal, then resets for the next episode.

  The dream only advances while a movement key is held: one tick with a key down == one WM
  step (frame_stride=5 PID substeps' worth of time). Release everything and time pauses,
  so idle frames never enter an episode.

BATCH SIZE (2026-08-29)
  ``--target_episodes N`` is a cap on the TOTAL number of saved episodes in the output
  directory, not on what this run adds: a directory already holding 17 of 30 records 13
  more and exits, one holding 30 exits immediately -- before a CUDA context, the WM,
  MuJoCo/EGL or any window exists. Only successful auto-saves count; ESC does not.
  Every TASKS entry carries its own default (the size of its start bank).

DISPLAY
  The decoded dream frame, upscaled, with the task1 goal drawn as a green T outline, the
  two commanded pusher targets as filled dots, and a HUD with episode id / recorded steps /
  the CV-labelled position and angle errors of the current frame.
  CHANGED (ADDED 2026-10-25): ``--show_keys`` adds a strip under the help line with the 8
  movement keys laid out like the keyboard (W/A/S/D left, I/J/K/L right); a key lights up in
  its pusher's dot colour while the current tick holds it. Display only: the recorded frames
  are the WM's own, so the episodes are the same with or without it.

OUTPUT -- exactly the episode contract ``rl/dice/convert.py:load_episode`` already reads:
    ep{N:03d}.hdf5          action (T,4) float32 NORMALIZED [-1,1] (commanded)
                            obs/images/top_pov (T,128,128,3) uint8 (decoded dream frames)
    ep{N:03d}.meta.npz      reward, pose_cxcytheta (CV on dream frames; NaN rows where CV
                            failed), action_achieved (S1: the commanded target in metres --
                            the WM has no FK; |achieved-commanded| measured 0.15-0.84 px in
                            MuJoCo), box_dist, pos_err, ang_err, success, cv_ok, start_frame,
                            start_state (the reset obs state: last warmup action, normalized;
                            convert.py uses it as the t=0 observation state)
    ep{N:03d}.summary.json  done marker, goal_state (THIS episode's goal), start_bank_draw,
                            start_pose_cxcytheta_px, base_goal, provenance

  action[i] and frame[i] are COLOCATED (frame[i] is what action[i] produced) -- the demo
  schema's convention, so convert.py's off-by-one shift applies unchanged.

REAL DOMAIN (CHANGED, ADDED 2026-09-14; CHANGED 2026-11-12: --task ours_medium_up11 |
ours_medium_up11_train30 on outputs/pusht_real, replacing real_centre1 of the deleted camera-1 model)
  The real-data checkpoint has no simulator behind it; its bank holds RECORDED windows (ten
  real frames + achieved-EE history, then the dreamed retreat of the grippers to HOME). The
  model's own action affine (normalizer="ckpt") is not the one its policies act in: the task
  sets policy_normalizer (repro_assets/pusht_real_action_normalizer.json, the OURS affine), so
  the keys, `state`, the saved ``action`` / ``start_state`` and ``action_achieved`` are in /
  from those POLICY units and the env converts at the dream (rl/dice/wm_wrapper.py). Screen
  directions come from the task's calibration through the FULL 2x2 (the real camera has
  world-y along screen-x), so the same keys keep their on-screen meaning; for the sim
  calibration this reduces to the old wx/wy rule exactly. Launcher: collect/run_teleop_up11.sh.

KNOWN LIMITS, MEASURED ELSEWHERE
  * The mainline WM attention kernel is not pinned to MATH, so replaying the same key
    sequence does not bitwise reproduce. Human-in-the-loop collection does not need
    determinism; the files record what actually happened.
  * The success gate reads the CV labeler on decoded frames. Its own noise is p95 1.13 px /
    5.26 deg against ground truth, so the 5 deg default sits inside the labeler's noise
    band, and in squeeze windows theta flips by +-90 deg and the gate cannot fire. Steer
    to a visually clean pose; the gate confirms, it does not measure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.pusht_assets import ActionNormalizer, PoseCalibration  # noqa: E402
from rl.dice.convert import t_template                          # noqa: E402
from rl.reward.teleop_advisor import RewardAdvisor, DEFAULT_SOCKET   # noqa: E402  CHANGED (2026-10-15): live Robometer panel, off unless toggled

KEY_ESC = "Key.esc"

# CHANGED (2026-09-27): task registry -- `--task` picks goal + START BANK + default out dir
# (`--goal`/`--out` still override individually). The two tasks are the RL finetune's
# (rl/dice/cfg/finetune/task/{easy,medium}.yaml) and start from the SAME banks the RL env
# resets from. The live-noise families of 2026-08 (task1/task2/centre2/taskC/taskD) had no
# bank and went with the live-noise path.
TASKS = {
    # CHANGED (2026-09-27, user): the two names were SWAPPED by difficulty -- easy = centre1 (90 deg,
    # was "medium"), medium = rot180tele (180 deg, was "easy"). Records written before the swap
    # (outputs/diagnostics/*) use the old names.
    # easy = centre_task1: T at (44, 36) +-5 px, 59.15 +-15 deg, rotate 90 deg clockwise
    # to the image centre (a physics-scanned start box, see outputs/diagnostics/centre_bc_20260824).
    # The 50 draws are the starts of the 50 demos of data/wm_demos/centre_task1 (baked 2026-09-16).
    "easy": dict(goal="repro_assets/goals/sim_centre_cw90_goal.pt",
                 out="data/wm_demos/centre_task1",
                 start_bank="repro_assets/reset_sets/centre_task1_bc50_bank/manifest.json",
                 target_episodes=50),
    # medium = CENTRE start, rotate the T by 180 deg: T ~18 px from the image centre +-4 px,
    # base angle 59.15 +-15 deg; goal (64, 64, -120.85) = base + 180. The 20 draws are the
    # starts of the user's 2026-09-25 demos (rot180tele_bc20.json, baked 2026-09-27).
    "medium": dict(goal="repro_assets/goals/sim_centre_rot180_goal.pt",
                   out="data/wm_demos/rot180tele",
                   start_bank="repro_assets/reset_sets/rot180tele_bc20_bank/manifest.json",
                   target_episodes=20),
    # CHANGED (2026-11-12, user): the REAL-domain task medium_up11 on the real PushT model
    # outputs/pusht_real (replaces real_centre1 of the deleted camera-1 model; was registered at
    # runtime by outputs/diagnostics/medium_center_20261029/code/teleop/teleop_up11.py). No MuJoCo:
    # the start is a recorded window of the task's bank, the T around (60, 71) at about -155 deg;
    # rotate it 180 deg and push it up into the outline at (64, 59), 25 deg. wm_ckpt / cv_preset /
    # calib switch the whole stack to the real model. policy_normalizer = the OURS affine: keys,
    # `state` and the saved actions are in those POLICY units, the env converts to the model's own
    # affine (normalizer="ckpt") only where the dream consumes a command (rl/dice/wm_wrapper.py).
    #   ours_medium_up11          the 20 TRAIN starts, each once (the 2026-10-29 split)
    #   ours_medium_up11_train30  the 30 TRAIN starts of the second split (2026-11-04, -155 +- 30 deg)
    "ours_medium_up11": dict(goal="repro_assets/goals/ours_medium_up11_goal.pt",
                             out="data/wm_demos/ours_medium_up11",
                             start_bank="repro_assets/reset_sets/ours_medium_up11_bank/manifest.json",
                             wm_ckpt="outputs/pusht_real/checkpoints/pusht_real.ckpt",
                             cv_preset="REAL",
                             calib="repro_assets/pusht_real_pose_calib.json",
                             normalizer="ckpt",
                             policy_normalizer="repro_assets/pusht_real_action_normalizer.json",
                             target_episodes=20),
}
# CHANGED (2026-11-12): the second split = the same task with its own bank and output folder
TASKS["ours_medium_up11_train30"] = dict(
    TASKS["ours_medium_up11"], out="data/wm_demos/ours_medium_up11_train30",
    start_bank="repro_assets/reset_sets/ours_medium_up11_train30_bank/manifest.json", target_episodes=30)

# key -> (arm, screen direction (dx, dy)) in the +right/+down pixel convention. The world
# signs come from the calibration at runtime, so a convention change cannot flip controls.
# CHANGED (2026-09-14): the first field is the KEY GROUP (0 = wasd, 1 = ijkl), mapped to an
# arm index per reset by TeleopSession._key_arms (wasd = the arm on the screen LEFT).
KEYMAP = {
    "w": (0, (0, -1)), "s": (0, (0, +1)), "a": (0, (-1, 0)), "d": (0, (+1, 0)),
    "i": (1, (0, -1)), "k": (1, (0, +1)), "j": (1, (-1, 0)), "l": (1, (+1, 0)),
}
GREEN = (80, 220, 80)
ARM_COLORS = ((255, 200, 0), (255, 0, 200))       # BGR: left arm, right arm
HELP = ("wasd left pusher   ijkl right pusher   ESC reset   q quit   "
        "(recording is automatic; saves itself at pos/ang tolerance)")
# CHANGED (ADDED 2026-10-25): the --show_keys strip -- its height and one key's square side / gap, px of the window
KEY_PANEL_H, KEY_SIZE, KEY_GAP = 96, 34, 6


# CHANGED (ADDED 2026-08-29): how many episodes a directory ALREADY holds, so
# --target_episodes can mean "total in this directory" and a session can be interrupted
# and resumed without re-recording or renumbering anything.
def count_saved_episodes(out_dir: str | Path) -> int:
    """Successfully saved episodes in ``out_dir``.

    An episode counts only when all three files ``_save_episode`` writes exist
    (ep*.hdf5 + .meta.npz + .summary.json) AND the summary is marked done -- exactly the
    contract ``rl/dice/convert.py`` and ``env.reset_sets from-demos`` consume later. A
    half-written episode (killed mid-save) or an attempt abandoned with ESC (which never
    reaches ``_save_episode``) does not count. Never touches the files.
    """
    d = Path(out_dir)
    if not d.is_dir():
        return 0
    n = 0
    for h5 in d.glob("ep*.hdf5"):
        summary = h5.with_suffix(".summary.json")
        if not (h5.with_suffix(".meta.npz").exists() and summary.exists()):
            continue
        try:
            if json.loads(summary.read_text()).get("done"):
                n += 1
        except (OSError, ValueError):
            continue
    return n


class TeleopSession:
    """Env + command state + recording buffer, GUI-free.

    ``tick(keys)`` consumes the currently-held key names (pynput spelling: single chars
    plus ``Key.space`` / ``Key.esc``) and returns an event string, so a test can drive a
    whole collection session without a display or a real keyboard.
    """

    def __init__(
        self,
        env,
        out_dir: str | Path,
        calib: PoseCalibration,
        provenance: dict | None = None,
        dstep: float = 0.05,
        display_scale: int = 5,
        pos_tol: float = 2.0,
        ang_tol: float = 5.0,
        rng: np.random.Generator | None = None,
        # CHANGED (ADDED 2026-08-29): cap on the TOTAL saved episodes in out_dir;
        # None -> unlimited, the historical behaviour
        target_episodes: int | None = None,
        # CHANGED (ADDED 2026-10-15): live Robometer panel (keys m / p); None = no keys, no panel
        advisor: "RewardAdvisor | None" = None,
        # CHANGED (ADDED 2026-10-25): draw the 8 movement keys under the frame (display only)
        show_keys: bool = False,
        # CHANGED (ADDED 2026-11-22): the jog step in MILLIMETRES per axis per tick; None = `dstep` (normalised units, the old jog)
        step_mm: float | None = None,
    ) -> None:
        self.env = env
        self.advisor = advisor
        self.show_keys = bool(show_keys)
        self.norm: ActionNormalizer = env.norm
        self.goal: dict = env.goal
        self.base_goal: dict = dict(env.goal)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.calib = calib
        self.provenance = dict(provenance or {})
        self.dstep = float(dstep)
        self.S = int(display_scale)
        self.pos_tol = float(pos_tol)
        self.ang_tol = float(ang_tol)
        self.rng = rng if rng is not None else np.random.default_rng(0)

        s = np.asarray(self.norm.scale, dtype=np.float64)
        assert (s > 0).all(), "the screen-direction sign logic assumes a positive scale"
        # CHANGED (ADDED 2026-11-22, user: "把BC的默认脚本改成每个方向移动的距离恒定5mm每一步"): with step_mm every axis moves the
        # same DISTANCE per tick. The keys act in the policy's normalised units (normalize(x) = x * scale + offset, x in metres),
        # so one tick is step_mm / 1000 * scale of that axis. The old jog, dstep = 0.05 units on every axis, was 9.5 / 14.9 mm
        # (x / y) in the sim model's units and 12.5 / 10.0 / 8.4 mm in the real one's -- about 3x the world-model data's median
        # step (4.8 / 5.5 mm). The other tasks' teleops
        # already jog 5 mm (collect/teleop_ee8_wm.py). step_mm=None keeps the old jog bit for bit.
        self.step_mm = None if step_mm is None else float(step_mm)
        self._dstep_axis = (np.full(4, self.dstep) if self.step_mm is None else self.step_mm / 1000.0 * s[:4])
        # CHANGED (2026-09-14): screen direction -> world axis through the calibration's FULL
        # 2x2, not its diagonal. The sim camera has world-x along screen-right and world-y
        # along screen-up (A diagonal), the real camera has world-y along screen-right and
        # world-x along screen-down (A anti-diagonal). Solving A v = s and keeping the sign of
        # the dominant component gives (+1,0)/(0,-1) for the sim calibration -- the old
        # wx/wy rule bit for bit -- and (0,+1)/(+1,0) for the real one.
        A = np.asarray(self.calib.A, dtype=np.float64).reshape(2, 2)
        self._screen2world: dict[tuple[int, int], np.ndarray] = {}
        for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = np.linalg.solve(A, np.array([sx, sy], dtype=np.float64))
            v[np.abs(v) < 0.05 * np.abs(v).max()] = 0.0      # drop the calibration's shear
            self._screen2world[(sx, sy)] = np.sign(v)
        self._tpl = t_template(128)
        self._goal_theta = float(np.degrees(
            np.arctan2(self.goal["sin_theta"], self.goal["cos_theta"])))

        self.ep_id = self._next_ep_id()
        # CHANGED (ADDED 2026-08-29): the batch counter is seeded from what is already on
        # disk, so an interrupted collection resumes toward the SAME total. ep_id keeps
        # coming from _next_ep_id() (max+1), so nothing existing is ever renumbered even
        # if an episode was deleted by hand and the two numbers disagree.
        self.target_episodes = None if target_episodes is None else int(target_episodes)
        self.n_saved = count_saved_episodes(self.out_dir)
        self._prev_keys: set[str] = set()
        # CHANGED (ADDED 2026-09-14; the only start since 2026-09-27): the env's start bank.
        # Saves walk a seeded permutation of the draws so a batch of len(bank) episodes covers
        # each start once; ESC (reset without a save) stays on the current draw.
        self._bank_order = self.rng.permutation(len(env._bank)).tolist()
        # CHANGED (2026-09-14): resume = continue THIS seed's permutation where it stopped:
        # the pointer starts at the number of episodes already saved under the same rng_seed
        # (re-run with --seed <that seed>; a different seed starts a fresh permutation).
        self._bank_ptr = self._saved_with_seed()
        self.last_start: dict | None = None
        self._wasd_arm, self._ijkl_arm = 0, 1               # set per reset by _key_arms()
        self.reset()

    def _saved_with_seed(self) -> int:
        """Saved episodes in out_dir whose summary carries this session's rng_seed."""
        seed = self.provenance.get("rng_seed", None)
        n = 0
        for s in self.out_dir.glob("ep*.summary.json"):
            try:
                j = json.loads(s.read_text())
            except (OSError, ValueError):
                continue
            if j.get("done") and j.get("rng_seed") == seed:
                n += 1
        return n

    def _next_ep_id(self) -> int:
        ids = [int(p.stem[2:]) for p in self.out_dir.glob("ep*.hdf5")]
        return (max(ids) + 1) if ids else 0

    @property
    def target_reached(self) -> bool:
        """True once out_dir holds --target_episodes saved episodes (never with no cap)."""
        return (self.target_episodes is not None
                and self.n_saved >= self.target_episodes)

    def reset(self) -> None:
        # the CURRENT bank draw; the pointer only advances after a successful save (tick),
        # so ESC retries the same start (user 2026-09-14)
        idx = int(self._bank_order[self._bank_ptr % len(self._bank_order)])
        obs = self.env.reset(options={"reset_idx": idx})
        self.last_start = dict(self.env.last_draw, bank_index=idx)
        # the env owns the episode's goal (the bank's fixed base goal)
        self.goal = self.env.goal
        self._goal_theta = float(np.degrees(
            np.arctan2(self.goal["sin_theta"], self.goal["cos_theta"])))
        self.cmd = np.asarray(obs["state"], dtype=np.float64).copy()
        # CHANGED (2026-09-14): wasd drives whichever arm sits further LEFT on screen, ijkl
        # the other, so the key labels match the picture in every camera. The sim camera has
        # arm 0 on the left (unchanged behaviour); the real camera has arm 0 on the RIGHT.
        self._wasd_arm, self._ijkl_arm = self._key_arms()
        # recording starts immediately: every WM step after a reset is part of the episode
        self.rec = {k: [] for k in ("action", "frame", "reward", "pose", "box_dist",
                                    "pos_err", "ang_err", "success", "cv_ok")}
        self._start_frame = self.env._rgb.copy()
        self._start_state = np.asarray(obs["state"], dtype=np.float32).copy()
        self._start_pose_px = getattr(self.env, "last_start_pose_px", None)
        self._rec_wall0 = time.time()
        self.last_info: dict = {}
        self.last_reward = float("nan")
        if self.advisor is not None:        # CHANGED (2026-10-15): a new take starts from the reset frame
            self.advisor.reset([self._rm_frame(self._start_frame)])

    def _key_arms(self) -> tuple[int, int]:
        """(arm for wasd, arm for ijkl) by the arms' screen x at the current command."""
        m = self.norm.unnormalize(self.cmd)
        a00, a01, _, _ = self.calib.A
        sx = [a00 * m[2 * k] + a01 * m[2 * k + 1] + self.calib.c[0] for k in (0, 1)]
        return (0, 1) if sx[0] <= sx[1] else (1, 0)

    def _rm_frame(self, rgb: np.ndarray) -> np.ndarray:
        """CHANGED (2026-10-15): the frame Robometer sees = the clean WM frame plus, by default, the thin green goal outline (what the RL policies
        see, env/pusht_assets.draw_goal_outline; the prompt describes it). --rm_no_goal_overlay sends the clean frame."""
        if self.advisor is None or not self.advisor.goal_overlay:
            return rgb
        from env.pusht_assets import draw_goal_outline
        return draw_goal_outline(np.ascontiguousarray(rgb.copy()), self.goal, self._tpl, thickness=self.advisor.goal_thickness)

    def _goal_errors(self, info: dict) -> tuple[float, float]:
        """(position px, |angle| deg) of the CV pose against the goal; NaN when CV failed."""
        if not info.get("cv_ok"):
            return float("nan"), float("nan")
        pos = float(np.hypot(info["cx"] - self.goal["cx"], info["cy"] - self.goal["cy"]))
        ang = abs(float((info["theta_deg"] - self._goal_theta + 180.0) % 360.0 - 180.0))
        return pos, ang

    # -- one loop tick -----------------------------------------------------

    def tick(self, keys) -> str:
        keys = set(keys)
        pressed = keys - self._prev_keys
        self._prev_keys = keys

        if "q" in pressed:
            return "quit"
        if KEY_ESC in pressed:
            self.reset()
            return "reset"
        if "m" in pressed or "p" in pressed:    # CHANGED (2026-10-15): Robometer panel on/off, next prompt
            if self.advisor is None:
                return "robometer: not available in this session"
            return self.advisor.toggle() if "m" in pressed else self.advisor.cycle_prompt()     # both return a "robometer ..." status line

        d = np.zeros(4)
        for k, (grp, (sx, sy)) in KEYMAP.items():
            if k in keys:
                arm = self._wasd_arm if grp == 0 else self._ijkl_arm     # CHANGED (2026-09-14)
                d[2 * arm:2 * arm + 2] += self._screen2world[(sx, sy)]   # CHANGED (2026-09-14)
        if not d.any():
            return "idle"
        self.cmd = np.clip(self.cmd + np.sign(d) * self._dstep_axis, -1.0, 1.0)     # CHANGED (2026-11-22): per-axis step
        # CHANGED (ADDED 2026-09-26): the env clips every command to its model's box
        # (env/reach_clip.py, always on); keep the jog target there too, so holding a key
        # against the box does not wind the command up past what the arm will ever reach
        self.cmd = np.clip(self.cmd, self.env._reach_lo, self.env._reach_hi)
        # CHANGED (2026-11-19): step_abs -- the jog target is an ABSOLUTE command; env.step() is the policy's interface and
        # takes increments only now (rl/dice/wm_env.py). What is recorded is unchanged (rl/dice/convert.py turns the
        # recorded targets into increments).
        _, r, _, info = self.env.step_abs(self.cmd)     # done is the env's opinion; the
        self.last_info, self.last_reward = info, float(r)   # tolerance gate ends episodes
        pos_err, ang_err = self._goal_errors(info)
        self.rec["action"].append(self.cmd.astype(np.float32).copy())
        self.rec["frame"].append(self.env._rgb.copy())
        if self.advisor is not None:       # CHANGED (2026-10-15)
            self.advisor.push(self._rm_frame(self.env._rgb))
        self.rec["reward"].append(float(r))
        self.rec["pose"].append([info["cx"], info["cy"], info["theta_deg"]])
        self.rec["box_dist"].append(float(info["box_dist"]))   # CHANGED (2026-09-14)
        self.rec["pos_err"].append(pos_err)
        self.rec["ang_err"].append(ang_err)
        self.rec["success"].append(bool(info["success"]))
        self.rec["cv_ok"].append(bool(info["cv_ok"]))
        if np.isfinite(pos_err) and pos_err <= self.pos_tol and ang_err <= self.ang_tol:
            path = self._save_episode()
            # CHANGED (ADDED 2026-08-29): count the save, and skip the reset once the
            # batch is complete -- main() breaks on `target_reached` right after this
            # tick, so there is no point paying for one more MuJoCo warmup render. The
            # event string is unchanged, so every existing `saved:` consumer still works.
            self.n_saved += 1
            self._bank_ptr += 1                            # CHANGED (2026-09-14): next start
            if not self.target_reached:
                self.reset()
            return f"saved:{path}"
        return "step"

    # -- persistence -------------------------------------------------------

    def _save_episode(self) -> Path:
        b = self.rec
        T = len(b["action"])
        actions = np.stack(b["action"])                              # (T,4) normalized
        out = self.out_dir / f"ep{self.ep_id:03d}.hdf5"
        with h5py.File(out, "w") as f:
            d = f.create_dataset("action", data=actions)
            # CHANGED (2026-09-14): name the affine actually used (the real stack has no json)
            # CHANGED (2026-11-12): with a policy normalizer the actions are in the POLICY units
            pn = self.provenance.get("policy_normalizer")
            d.attrs["space"] = ("normalized [-1,1] commanded target; metres via "
                                + ((f"the POLICY units {pn} (policy_normalizer; the env converts to the WM "
                                    "checkpoint's own action affine only where the dream consumes it)") if pn
                                   else "the WM checkpoint's own action affine (normalizer=ckpt)"
                                   if self.provenance.get("normalizer") == "ckpt"
                                   else "repro_assets/action_normalizer.json"))
            g = f.create_group("obs")
            g.create_dataset("images/top_pov", data=np.stack(b["frame"]),
                             compression="gzip", compression_opts=1)
            f.attrs["source"] = "collect.teleop_wm"

        np.savez_compressed(
            out.with_suffix(".meta.npz"),
            reward=np.asarray(b["reward"], np.float32),
            pose_cxcytheta=np.asarray(b["pose"], np.float32),
            action_achieved=self.norm.unnormalize(actions).astype(np.float32),   # S1
            box_dist=np.asarray(b["box_dist"], np.float32),    # CHANGED (2026-09-14)
            pos_err=np.asarray(b["pos_err"], np.float32),
            ang_err=np.asarray(b["ang_err"], np.float32),
            success=np.asarray(b["success"], bool),
            cv_ok=np.asarray(b["cv_ok"], bool),
            start_frame=self._start_frame,
            start_state=self._start_state,          # reset obs state (normalized)
        )

        finite = [m for m in b["box_dist"] if np.isfinite(m)]
        summary = {
            "done": True,
            "out": str(out),
            "collector": "keyboard_wm",
            "auto_success": {"pos_tol_px": self.pos_tol, "ang_tol_deg": self.ang_tol},
            "goal_state": self.goal,
            "base_goal": self.base_goal,
            "start_pose_cxcytheta_px": (list(self._start_pose_px)
                                        if self._start_pose_px is not None else None),
            # CHANGED (ADDED 2026-09-14): which recorded window this episode started from
            # (bank index + the draw's start pose; env.start_bank from-demos reads it)
            "start_bank_draw": self.last_start,
            "pose_source": "cv_on_dream_frames",
            "n_steps": T,
            "final_pos_err_px": float(b["pos_err"][-1]),
            "final_ang_err_deg": float(b["ang_err"][-1]),
            # CHANGED (2026-09-14, user): box distance (max(pos/4px, ang/6deg)) replaces MPD
            "final_box_dist": float(b["box_dist"][-1]),
            "best_box_dist": float(min(finite)) if finite else float("nan"),
            "box_reached": bool(finite and min(finite) <= 1.0),
            "cv_ok_rate": float(np.mean(b["cv_ok"])),
            "wall_time_s": round(time.time() - self._rec_wall0, 1),
            # CHANGED (2026-11-22): with step_mm the per-axis step in normalised units (a list); else the old scalar
            "dstep": self.dstep if self.step_mm is None else [float(x) for x in self._dstep_axis],
            "step_mm": self.step_mm,
            **self.provenance,
        }
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[teleop] saved ep{self.ep_id:03d}  T={T}  "
              f"final {summary['final_pos_err_px']:.2f}px/"
              f"{summary['final_ang_err_deg']:.2f}deg  -> {out}", flush=True)
        self.ep_id += 1
        return out

    # -- drawing -----------------------------------------------------------

    def _goal_poly(self, pts: np.ndarray) -> np.ndarray:
        th = np.radians(self._goal_theta)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        p = (pts @ R.T + np.array([self.goal["cx"], self.goal["cy"]])) * self.S
        return p.astype(np.int32).reshape(-1, 1, 2)

    def _draw_goal(self, big: np.ndarray) -> None:
        cv2.polylines(big, [self._goal_poly(self._tpl)], True, GREEN, 2, cv2.LINE_AA)

    def _draw_cmd_markers(self, big: np.ndarray) -> None:
        # planar affine only: the calibration's w-term is the T's own centroid offset and
        # does not apply to an arbitrary world point, so markers are good to a few px
        m = self.norm.unnormalize(self.cmd)
        a00, a01, a10, a11 = self.calib.A
        c0, c1 = self.calib.c
        for arm, color in enumerate(ARM_COLORS):
            x, y = m[2 * arm], m[2 * arm + 1]
            px = a00 * x + a01 * y + c0
            py = a10 * x + a11 * y + c1
            cv2.circle(big, (int(round(px * self.S)), int(round(py * self.S))),
                       5, color, -1, cv2.LINE_AA)

    def _key_panel(self, width: int) -> np.ndarray:
        """CHANGED (ADDED 2026-10-25, --show_keys): the 8 movement keys as two keypads, wasd left and ijkl right as on the
        keyboard, each key placed by its KEYMAP screen direction (up on top; left / down / right below). A key is filled in its
        pusher's dot colour (ARM_COLORS) while it is in the key set the last tick() consumed -- what actually moved the dream;
        a capital letter (caps lock / shift) is not a movement key and stays dark."""
        panel = np.full((KEY_PANEL_H, width, 3), 24, np.uint8)
        font, k, g = cv2.FONT_HERSHEY_SIMPLEX, KEY_SIZE, KEY_GAP
        pad_w = 3 * k + 2 * g
        y0 = (KEY_PANEL_H - (2 * k + g)) // 2
        labels = []
        for grp, x0 in ((0, 20), (1, width - 20 - pad_w)):
            color = ARM_COLORS[self._wasd_arm if grp == 0 else self._ijkl_arm]
            for key, (kg, (sx, sy)) in KEYMAP.items():
                if kg != grp:
                    continue
                x, y = x0 + (1 + sx) * (k + g), y0 + (0 if sy < 0 else 1) * (k + g)
                on = key in self._prev_keys
                if on:
                    cv2.rectangle(panel, (x, y), (x + k, y + k), color, -1, cv2.LINE_AA)
                cv2.rectangle(panel, (x, y), (x + k, y + k), color if on else (90, 90, 90), 2, cv2.LINE_AA)
                (tw, th), _ = cv2.getTextSize(key.upper(), font, 0.7, 2)
                cv2.putText(panel, key.upper(), (x + (k - tw) // 2, y + (k + th) // 2), font, 0.7,
                            (24, 24, 24) if on else (150, 150, 150), 2, cv2.LINE_AA)
            labels.append(("left pusher" if grp == 0 else "right pusher", color, x0))
        (lw, lh), _ = cv2.getTextSize(labels[0][0], font, 0.5, 1)
        (rw, _), _ = cv2.getTextSize(labels[1][0], font, 0.5, 1)
        if 20 + pad_w + 12 + lw + 24 + rw + 12 + pad_w + 20 <= width:      # names only where they fit (the default scale 5 has room)
            yl = (KEY_PANEL_H + lh) // 2
            cv2.putText(panel, labels[0][0], (labels[0][2] + pad_w + 12, yl), font, 0.5, labels[0][1], 1, cv2.LINE_AA)
            cv2.putText(panel, labels[1][0], (labels[1][2] - 12 - rw, yl), font, 0.5, labels[1][1], 1, cv2.LINE_AA)
        return panel

    def render(self) -> np.ndarray:
        S, W = self.S, 128 * self.S
        header, footer = 44, 28
        big = cv2.resize(cv2.cvtColor(self.env._rgb, cv2.COLOR_RGB2BGR), (W, W),
                         interpolation=cv2.INTER_NEAREST)
        self._draw_goal(big)
        self._draw_cmd_markers(big)

        canvas = np.full((header + W + footer, W, 3), 24, np.uint8)
        canvas[header:header + W] = big

        pos_err, ang_err = self._goal_errors(self.last_info)
        err_s = ("--" if not self.last_info else
                 f"pos {pos_err:.1f}px  ang {ang_err:.1f}deg" if np.isfinite(pos_err)
                 else "cv-fail")
        near = (np.isfinite(pos_err)
                and pos_err <= 2 * self.pos_tol and ang_err <= 2 * self.ang_tol)
        t = len(self.rec["action"])
        cv2.putText(canvas, f"ep {self.ep_id:03d}  t={t:03d}  {err_s}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    GREEN if near else (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, HELP, (10, header + W + 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (180, 180, 180), 1, cv2.LINE_AA)
        if self.show_keys:                    # CHANGED (ADDED 2026-10-25)
            canvas = np.vstack([canvas, self._key_panel(W)])
        panel = None if self.advisor is None else self.advisor.panel(canvas.shape[0])   # CHANGED (2026-10-15): None while off
        return canvas if panel is None else np.hstack([canvas, panel])


# -- entry point -----------------------------------------------------------


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", default="task1", choices=sorted(TASKS),
                   help="which task to collect for: picks the goal .pt and the default "
                        "--out directory (see TASKS at the top of this file)")
    p.add_argument("--out", default=None,
                   help="episode directory; default: the task's own dir ("
                        + "; ".join(f"{k} -> {v['out']}" for k, v in sorted(TASKS.items()))
                        + ")")
    p.add_argument("--goal", default=None,
                   help="goal .pt; default: the task's goal from TASKS")
    # CHANGED (2026-11-22, user): the default jog is 5 mm per axis per tick (--step_mm). --dstep, when given, restores the old
    # jog in normalised units (0.05 = every recording before 2026-11-22) and --step_mm is ignored.
    p.add_argument("--step_mm", type=float, default=5.0,
                   help="per-held-tick move in MILLIMETRES, the same on every axis (default 5 = the other tasks' teleops)")
    p.add_argument("--dstep", type=float, default=None,
                   help="the OLD jog: per-held-tick move in normalized action units (0.05 before 2026-11-22). "
                        "Given, it replaces --step_mm")
    p.add_argument("--pos_tol", type=float, default=2.0,
                   help="auto-success position threshold, px (CV pose vs goal)")
    p.add_argument("--ang_tol", type=float, default=5.0,
                   help="auto-success angle threshold, deg (CV pose vs goal)")
    p.add_argument("--scale", type=int, default=5, help="display upscale factor")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=None,
                   help="rng seed of the bank permutation the saves walk. Default: derived "
                        "from the clock; re-run with an earlier session's seed (recorded in "
                        "every summary) to resume its permutation where it stopped.")
    # CHANGED (ADDED 2026-08-22): who teleoperated this batch. Written into every
    # ep*.summary.json as `operator`, so batches collected by different people stay
    # attributable after the episode directories are merged or re-converted.
    p.add_argument("--operator", default=None,
                   help="name of the person teleoperating (e.g. --operator xinyi); "
                        "recorded per episode in the summary's `operator` field")
    # CHANGED (ADDED 2026-08-29): batch size as a TOTAL, not a per-run count
    p.add_argument("--target_episodes", type=int, default=None,
                   help="stop once the OUTPUT DIRECTORY holds this many saved episodes. "
                        "This is a total, not this run's count: a directory with 17 of 30 "
                        "records 13 more, one with 30 exits immediately. Only successful "
                        "auto-saves count. Default: the task's own value ("
                        + "; ".join(f"{k} -> {v['target_episodes']}"
                                    for k, v in sorted(TASKS.items())
                                    if v.get("target_episodes"))
                        + "), unlimited for every other task")
    # CHANGED (ADDED 2026-10-15): live Robometer panel (rl/reward/teleop_advisor.py; server: collect/run_robometer_server.sh)
    p.add_argument("--robometer", action="store_true",
                   help="start with the Robometer panel ON (refuses to start if the server is not up); "
                        "without it the panel is off and `m` tries to connect when pressed")
    p.add_argument("--rm_sock", default=DEFAULT_SOCKET, help="unix socket of the Robometer server")
    p.add_argument("--rm_prompt", default=None, help="free-text instruction; becomes the first prompt (p steps through the task's own)")
    p.add_argument("--rm_every", type=int, default=2, help="score a prefix every N frames (newest first, older ones back-filled)")
    p.add_argument("--rm_window", type=int, default=16, help="frames per query, spread uniformly over the take's prefix")
    p.add_argument("--rm_threshold", type=float, default=0.5, help="success probability at which the panel flags SUCCESS")
    p.add_argument("--rm_no_goal_overlay", action="store_true",
                   help="send the clean WM frames; default: the thin green goal outline is drawn into them and the prompts describe it")
    p.add_argument("--rm_goal_thickness", type=int, default=2, help="line width (px of the 128-px frame) of that outline; the RL policies see 1")
    # CHANGED (ADDED 2026-10-25, user: "增加一个mode ... 显示我在键盘敲击的是哪个键")
    p.add_argument("--show_keys", action="store_true",
                   help="draw the 8 movement keys under the frame and light up the ones held (display only)")
    return p.parse_args()


def build_session(out_dir: str | Path, goal: str, start_bank: str, dstep: float = 0.05,
                  scale: int = 5, device: str = "cuda:0", pos_tol: float = 2.0,
                  ang_tol: float = 5.0, seed: int = 0,
                  target_episodes: int | None = None,
                  # CHANGED (ADDED 2026-09-14): real-domain stack; None -> the sim stack
                  wm_ckpt: str | None = None, cv_preset: str | None = None,
                  calib: str | None = None, normalizer: str | None = None,
                  advisor: "RewardAdvisor | None" = None,      # CHANGED (2026-10-15)
                  show_keys: bool = False,                     # CHANGED (ADDED 2026-10-25)
                  # CHANGED (ADDED 2026-11-12): the POLICY units (rl/dice/wm_wrapper.py policy_normalizer);
                  # None -> the model's own units (unchanged behaviour)
                  policy_normalizer: str | None = None,
                  # CHANGED (ADDED 2026-11-22): jog step in mm per axis; None -> `dstep` (unchanged behaviour)
                  step_mm: float | None = None) -> TeleopSession:
    """Construct env + session (GUI-free; a test can drive it through tick()).
    `goal` + `start_bank` = the task (TASKS entry); the bank is the only start.
    `target_episodes` = cap on the TOTAL saved episodes in `out_dir`; None -> unlimited.
    `wm_ckpt` / `cv_preset` / `calib` / `normalizer` = the real-domain stack (TASKS entry);
    None -> the sim checkpoint, the SIM_RED preset, the MuJoCo calibration and the
    repro_assets action affine, i.e. exactly the RL env's stack.
    `policy_normalizer` (CHANGED 2026-11-12) = the affine the keys, `state` and the saved actions
    are in when it is not the model's own; recorded in every summary's provenance."""
    from rl.dice.wm_wrapper import DEFAULTS, IWSPushTWMWrapper

    env_kw: dict = dict(start_bank=str(start_bank))
    if wm_ckpt:
        env_kw["wm_ckpt"] = wm_ckpt
    if cv_preset:
        env_kw["cv_preset"] = cv_preset
    if normalizer:
        env_kw["normalizer"] = normalizer
    if policy_normalizer:                                      # CHANGED (ADDED 2026-11-12)
        env_kw["policy_normalizer"] = policy_normalizer
    # max_episode_steps effectively infinite: the tolerance gate, not the env, ends episodes
    env = IWSPushTWMWrapper(goal=goal, device=device, max_episode_steps=10 ** 9, **env_kw)
    calib_path = calib or "repro_assets/mujoco_pose_calib.json"
    calib = PoseCalibration.load(REPO_ROOT / calib_path)
    provenance = dict(wm_ckpt=str(wm_ckpt or DEFAULTS["wm_ckpt"]), goal=str(goal),
                      start_bank=str(start_bank), cv_preset=str(cv_preset or "SIM_RED"),
                      calib=calib_path, normalizer=str(normalizer or DEFAULTS["normalizer"]),
                      rng_seed=int(seed))
    if policy_normalizer:                                      # CHANGED (ADDED 2026-11-12)
        provenance["policy_normalizer"] = str(policy_normalizer)
    return TeleopSession(env, out_dir, calib, provenance=provenance,
                         dstep=dstep, display_scale=scale,
                         pos_tol=pos_tol, ang_tol=ang_tol,
                         rng=np.random.default_rng(int(seed)),
                         target_episodes=target_episodes, advisor=advisor,
                         show_keys=show_keys,                 # CHANGED (ADDED 2026-10-25)
                         step_mm=step_mm)                     # CHANGED (ADDED 2026-11-22)


def main() -> int:
    args = _parse()
    # CHANGED (2026-08-20): --task resolves goal + out dir; explicit flags still win
    out = args.out or TASKS[args.task]["out"]
    goal = args.goal or TASKS[args.task]["goal"]
    # CHANGED (ADDED 2026-08-29): resolved FIRST, before a CUDA context, the WM,
    # MuJoCo/EGL or a window exists, so re-running a finished batch is a cheap no-op
    # (measured 1 ms). Explicit flag > the task's own value > unlimited.
    target = (int(args.target_episodes) if args.target_episodes is not None
              else TASKS[args.task].get("target_episodes"))
    have = count_saved_episodes(out)
    if target is not None and have >= target:
        print(f"[teleop] {out} already holds {have} saved episode(s), "
              f"target_episodes={target} -- nothing to record. "
              f"Pass a larger --target_episodes to add more.")
        return 0

    # CHANGED (ADDED 2026-10-15): the Robometer panel is built BEFORE the WM load so a missing server refuses early; inert until `m` / --robometer
    try:
        adv = RewardAdvisor(args.task, args.rm_sock, args.rm_prompt, args.rm_window, args.rm_every, args.rm_threshold,
                            goal_overlay=not args.rm_no_goal_overlay, goal_thickness=args.rm_goal_thickness)
    except KeyError as e:                       # a task without prompts must not break plain teleoperation
        if args.robometer:
            raise SystemExit(str(e))
        adv = None
        print(f"[teleop] Robometer panel unavailable for this task ({str(e)[:80]})", flush=True)
    if args.robometer and adv is not None:
        print(f"[teleop] {adv.toggle()}", flush=True)
        if not adv.enabled:
            raise SystemExit("--robometer needs the server: bash collect/run_robometer_server.sh (or drop the flag and press m later)")

    import os
    import torch
    seed = int(time.time()) % 1_000_000 if args.seed is None else int(args.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = TASKS[args.task]
    # CHANGED (2026-11-22): --dstep given -> the old normalised jog; otherwise --step_mm (default 5 mm per axis)
    step_mm = None if args.dstep is not None else float(args.step_mm)
    ses = build_session(out, goal, task["start_bank"], 0.05 if args.dstep is None else args.dstep, args.scale, args.device,
                        pos_tol=args.pos_tol, ang_tol=args.ang_tol, seed=seed,
                        target_episodes=target,
                        # CHANGED (ADDED 2026-09-14): real-domain stack from the task entry
                        wm_ckpt=task.get("wm_ckpt"), cv_preset=task.get("cv_preset"),
                        calib=task.get("calib"), normalizer=task.get("normalizer"), advisor=adv,
                        show_keys=args.show_keys,             # CHANGED (ADDED 2026-10-25)
                        policy_normalizer=task.get("policy_normalizer"),   # CHANGED (ADDED 2026-11-12)
                        step_mm=step_mm)                                   # CHANGED (ADDED 2026-11-22)
    print("[teleop] jog step per tick: " + (f"{step_mm:g} mm on every axis (normalised {np.round(ses._dstep_axis, 4).tolist()})"
                                            if step_mm is not None else f"{ses.dstep:g} normalised units on every axis (the old jog)"),
          flush=True)
    ses.provenance["task"] = args.task
    # CHANGED (ADDED 2026-08-22): batch attribution -- lands in every summary.json
    if args.operator:
        ses.provenance["operator"] = args.operator
    from yixuan_utilities.keyboard_utils import KeyReader
    reader = KeyReader()

    print(f"[teleop] task={args.task}  goal={goal}")
    print(f"[teleop] out={out}  next episode: ep{ses.ep_id:03d}"
          + (f"  ({ses.n_saved}/{target} saved, {target - ses.n_saved} to go)"
             if target is not None else ""))
    print(f"[teleop] start bank: {task['start_bank']} ({len(ses.env._bank)} draws, "
          f"permutation seed {seed}; {ses._bank_ptr} already saved under it)")
    print(f"[teleop] controls: {HELP}")
    if adv is not None:
        print(f"[teleop] Robometer panel: m on/off, p next prompt (server: bash collect/run_robometer_server.sh; {len(adv.prompts)} prompts for this task)")
    win = f"WM teleop ({args.task})"
    try:
        while True:
            ev = ses.tick(reader.read())
            if ev == "quit":
                break
            if ev.startswith(("saved", "reset", "robometer")):      # CHANGED (2026-10-15): + the panel's status lines
                print(f"[teleop] {ev}", flush=True)
            # CHANGED (ADDED 2026-08-29): the batch is complete -- leave through the same
            # `finally` that a `q` quit uses, so the window and the env close normally
            if ses.target_reached:
                print(f"[teleop] target reached: {ses.n_saved}/{ses.target_episodes} "
                      f"episodes in {out}", flush=True)
                break
            cv2.imshow(win, ses.render())
            cv2.waitKey(1)
            if ev == "idle":
                time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n[teleop] interrupted; nothing in progress is saved", flush=True)
    finally:
        cv2.destroyAllWindows()
        if adv is not None:
            adv.close()                          # CHANGED (2026-10-15)
        ses.env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
