"""MuJoCo-rendered warmup windows for the WM env's START BANK.

Purpose: realise one recorded reset draw (env/reset_sets.py) as a real WINDOW x stride-5
frame sequence. The base frame's full qpos is restored in MuJoCo (`FastExecutor`, the
verbatim collector dynamics), the T's free joint is moved to the draw's start pose, and the
hold sequence is rendered -- real frames, real achieved-EE action history, so the WM warmup
discipline (no synthetic frames, INBOUND action[i] -> frame[i]) holds.

CHANGED (2026-09-27): the only caller is `env/start_bank.py from-reset-set`, which bakes a
reset set's draws ONCE into a bank; the WM env (rl/dice/wm_wrapper.py) resets from that bank
and never touches MuJoCo. The continuous-noise `sample()` of 2026-08-15 was deleted with the
env's live-noise reset path.
"""
from __future__ import annotations

import numpy as np

SETTLE_SUBSTEPS = 10      # post-teleport contact/rest transient, not recorded


class MJWarmupSampler:
    """Perturbed-start warmup generator around one base demo frame."""

    def __init__(self, hdf5_path: str, frame: int, *, stride: int = 5,
                 window: int = 10, seed: int = 0):
        # CHANGED (2026-08-15): SimPushTExecutor -> FastExecutor. The slow executor
        # renders 480x640 twice per 0.02s substep (~55 s/sample under osmesa);
        # FastExecutor.substep_plan advances IDENTICAL physics render-free
        # (bitwise-verified by fast_executor.check_step_equivalence) and we render
        # only the `window` frames the WM actually consumes (~10x fewer renders).
        from env.fast_executor import FastExecutor
        from env.sim_pusht_executor import get_current_arm_positions
        self._arm_pos = get_current_arm_positions
        self.ex = FastExecutor(seed=seed)
        self.hdf5_path, self.frame = str(hdf5_path), int(frame)
        self.stride, self.window = int(stride), int(window)

    def _capture(self) -> tuple[np.ndarray, np.ndarray]:
        """One render + FK readout of the CURRENT state (frame_u8, achieved_ee)."""
        obs = self.ex._obs()
        return (self.ex._preprocess(obs["images"]["top_pov"]),
                self._arm_pos(obs, self.ex.kin_helper,
                              self.ex.world_t_bases).astype(np.float64))

    # CHANGED (ADDED 2026-08-19): realise a RECORDED draw (env/reset_sets.py). Uses the
    # collector's centroid-exact start perturbation (apply_start_noise: A^-1 + w-term
    # compensation, calibration yaw sign) so the WM start for draw D is the same T pose the
    # MuJoCo eval env produces for D.
    def sample_from_draw(self, draw: dict, calib) -> tuple[np.ndarray, np.ndarray, tuple]:
        """-> (frames (W,128,128,3) u8, actions_m (W,4) world metres,
        t_pose (x, y, yaw) after settling) for one recorded draw."""
        from env.reset_sets import apply_start_noise
        self.ex.reset_to_frame(self.hdf5_path, self.frame)
        apply_start_noise(self.ex, calib, draw)
        return self._window()

    def _window(self) -> tuple[np.ndarray, np.ndarray, tuple]:
        """Settle, then render the WINDOW x stride hold sequence from the CURRENT state.
        (Body of the original sample(), unchanged.)"""
        # hold the grippers where the base frame left them; the achieved EE
        # (not the recorded PID target) is the WM's training action quantity
        hold = self.ex.get_achieved_ee().astype(np.float64)
        # CHANGED (2026-08-15): render-free stepping between captured frames;
        # physics is bitwise-identical to the old track() (see __init__ note).
        self.ex.track_plan(hold, SETTLE_SUBSTEPS)

        f0, a0 = self._capture()
        frames, acts = [f0], [a0]
        for _ in range(self.window - 1):
            self.ex.track_plan(hold, self.stride)
            f, a = self._capture()
            frames.append(f)
            acts.append(a)
        return (np.stack(frames), np.stack(acts).astype(np.float64),
                self.ex.get_t_pose())
