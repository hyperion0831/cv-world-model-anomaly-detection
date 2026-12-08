"""mp_local_ctrl.py -- the LOCAL CONTROLLER of the move_pillbottle_pad world-model env: the command the policy sends -> the pose the arm
actually reaches, so that the dream feeds the world model what it was trained on (achieved link6 poses).

= rl/dice/local_ctrl.RobotwinBimArm (lift pot / handover block) for mp: the RoboTwin simulator's own working arm and driver in a CHILD
PROCESS (mp_ctrl_server.py, the simulator's python and environment), the pill bottle out of reach. Interface = rl/dice/local_ctrl
.LocalController (reset / step / close), so WMEnvBase's hook (step_abs -> _ctrl_reach) works unchanged. Poses in and out: the env's
normalised 4-d [x y z g] (the world model's action affine), converted to raw metres for the child and back here. The reached pose = the
ACHIEVED link6 position + the COMMANDED gripper.

What it models: the physics step path in FREE SPACE -- the Workspace clip (box, reach ceiling, camera-view planes), the IK, the guarded
joint step and the joint drive's lag. What it cannot know: contact (the hand pressed on / stopped by the bottle, the bottle carried).

cfg (env.specific.local_ctrl): {kind: mp_sim, env_sh: sim/move_pillbottle_pad/env.sh, mp_code: sim/move_pillbottle_pad,
[bank: <bc starts bank.json>, gpu, log, settle_mm, settle_max]}."""
from __future__ import annotations

import os
import subprocess
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
from rl.dice.local_ctrl import RobotwinSimArm


class MpSimArm(RobotwinSimArm):
    kind = "mp_sim"
    server = "mp_ctrl_server.py"

    def __init__(self, env_sh: str, mp_code: str, scale, offset, bank: str | None = None, gpu=None, start_key: str = "start_id",
                 settle_mm: float = 0.5, settle_max: int = 40, boot_timeout: float = 300.0, log: str | None = None) -> None:
        self.start_key, self.settle_mm, self.settle_max = str(start_key), float(settle_mm), int(settle_max)
        self.scale, self.offset = np.asarray(scale, np.float64).reshape(4), np.asarray(offset, np.float64).reshape(4)
        self._dir = tempfile.mkdtemp(prefix="mpctrl_")
        addr = os.path.join(self._dir, "sock")
        self._listener = Listener(addr, family="AF_UNIX")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(mp_code), MP_OUT=os.path.join(self._dir, "out"))
        for k in ("PYOPENGL_PLATFORM", "IWS_REPO"):
            env.pop(k, None)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        server = Path(__file__).with_name(self.server)
        cmd = f'source "{env_sh}" && cd "$RT" && exec "$P" -u "{server}" "{addr}" "{bank or ""}"'
        self._log = open(log, "ab") if log else subprocess.DEVNULL
        self._proc = subprocess.Popen(["bash", "-c", cmd], env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        self._listener._listener._socket.settimeout(float(boot_timeout))
        self._conn = self._listener.accept()
        self.reset_err_mm, self.settle_steps, self.reset_state = 0.0, 0, None

    def _raw(self, a) -> np.ndarray:
        return (np.asarray(a, np.float64).reshape(4) - self.offset) / self.scale

    def _env(self, r) -> np.ndarray:
        return np.asarray(r, np.float64).reshape(4) * self.scale + self.offset

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        sid = int((meta or {}).get(self.start_key, 0))
        r = self._call("reset", sid, self._raw(state).tolist(), self.settle_mm, self.settle_max)
        self.reset_err_mm, self.settle_steps = float(r["err_mm"]), int(r["steps"])
        self.reset_state = self._env(r["state"])

    def step(self, target: np.ndarray) -> np.ndarray:
        return self._env(self._call("step", self._raw(target).tolist()))

    def diag(self) -> dict:
        """The last step's driver report of the working arm: ik_ok, guard, track_mm, rot_deg, target (raw [x y z g], clipped)."""
        return self._call("diag")


__all__ = ["MpSimArm"]
