"""Live Robometer panel for the teleop tools (2026-10-15, user: "把robometer作为teleop的一个可以开启的功能, 开启时它会提供一个成功的process,
针对不同任务除了不同的按键也有不同的prompt ... 让我teleop可以看到reward model建议的reward").

    adv = RewardAdvisor(task="robotwin_adjust_bottle", sock="/tmp/foundation_reward.sock")   # inert until toggled
    adv.reset(frames)            # a new take: the frames the take starts from (real history + warm window, or the reset frame)
    adv.push(frame_u8_rgb)       # every new frame of the take (cheap)
    adv.toggle() / adv.cycle_prompt()                 # keys m / p in the teleop
    panel = adv.panel(height)    # BGR image to hstack next to the teleop view, None while off

What it shows is what the RL interface (rl/reward/tracker.py) would see: the zero-shot Robometer-4B served by rl/reward/robometer_server.py is
asked, for a PREFIX of the take (``window`` frames spread uniformly over frames[0:n], first and last included: Robometer is order-dependent and
trained on growing prefixes), for the progress and the success probability of the LAST frame. Reward = the progress DIFFERENCE between
consecutive scored prefixes (potential-based, the return telescopes to P_now - P_first). The panel adds the success flag (success probability >=
``success_threshold``) and the curves over the take.

Queries run on a worker thread (one clip at a time, newest prefix first, then the older ones are back-filled so a prompt switch or a late
`m` fills the curve in); the teleop never waits on the model. Frames are uint8 RGB (N, H, W, 3), the protocol's own format.
Per-task prompts: rl/reward/prompts.py. Pure numpy + cv2 + the protocol client: no torch, no Robometer import (the model lives in the server).
"""
from __future__ import annotations

import textwrap
import threading
import time

import cv2
import numpy as np

from rl.reward.prompts import prompts_for
from rl.reward.protocol import FoundationRewardClient, FoundationRewardError
from rl.reward.tracker import prefix_indices

__all__ = ["RewardAdvisor", "DEFAULT_SOCKET"]

DEFAULT_SOCKET = "/tmp/foundation_reward.sock"
_BG, _FG, _DIM = (30, 30, 30), (235, 235, 235), (150, 150, 150)
_BLUE, _ORANGE, _GREEN, _RED = (255, 160, 60), (60, 160, 255), (90, 220, 90), (80, 80, 240)       # BGR
_F = cv2.FONT_HERSHEY_SIMPLEX


class RewardAdvisor:
    def __init__(self, task: str, sock: str = DEFAULT_SOCKET, prompt: str | None = None, window: int = 16, every: int = 2,
                 success_threshold: float = 0.5, history: bool = True, connect_timeout: float = 2.0, client=None,
                 goal_overlay: bool = True, goal_thickness: int = 2) -> None:
        if window < 1 or every < 1:
            raise ValueError(f"window and every must be >= 1, got {window}, {every}")
        self.task, self.sock = task, sock
        self.goal_overlay, self.goal_thickness = bool(goal_overlay), int(goal_thickness)   # PushT: the teleop draws the green goal outline into the frames sent
        self.prompts = prompts_for(task, prompt, self.goal_overlay)   # [(name, text)], first = default (KeyError for an unknown task)
        self.window, self.every, self.thr, self.history = int(window), int(every), float(success_threshold), bool(history)
        self.connect_timeout = float(connect_timeout)
        self._client, self._own_client = client, client is None
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = False
        self.enabled = False
        self.prompt_idx = 0
        self.take = 0                                             # bumped by reset(): results of an older take are dropped
        self.frames: list[np.ndarray] = []
        self.t0 = 0                                               # frames the take started with (the teleop's own frames begin here)
        self.scores: dict[int, dict[int, tuple[float, float]]] = {}      # prompt idx -> {prefix length n -> (progress, success)}
        self.inflight: int | None = None
        self.error: str | None = None
        self.backend = "?"
        self._times: list[float] = []                             # wall time of the last queries, for the rate display

    # -- lifecycle ---------------------------------------------------------------------------------
    def _connect(self) -> None:
        if self._client is None:
            self._client = FoundationRewardClient(self.sock, connect_timeout=self.connect_timeout)
        self.backend = f"{getattr(self._client, 'backend', '?')}"
        self.model = str(getattr(self._client, "model", "?"))   # CHANGED (2026-11-12): the served checkpoint, for the panel title
        if self.backend == "dummy":
            self.error = None

    def enable(self) -> str:
        """Connect (raises FoundationRewardError, caught by toggle) and start the worker."""
        self._connect()
        with self._cv:
            self.enabled, self.error = True, None
            if self._thread is None or not self._thread.is_alive():
                self._stop = False
                self._thread = threading.Thread(target=self._worker, name="robometer-advisor", daemon=True)
                self._thread.start()
            self._cv.notify_all()
        return self._status_line()

    def toggle(self) -> str:
        if self.enabled:
            with self._cv:
                self.enabled = False
            return "robometer OFF"
        try:
            return self.enable()
        except (FoundationRewardError, OSError, ValueError) as e:
            self.error = str(e)
            return f"robometer: no server ({str(e)[:90]}) -- start collect/run_robometer_server.sh"

    def _status_line(self) -> str:
        name, _ = self.prompts[self.prompt_idx]
        return f"robometer ON [{self.backend}] prompt {self.prompt_idx + 1}/{len(self.prompts)} {name}"

    def cycle_prompt(self) -> str:
        with self._cv:
            self.prompt_idx = (self.prompt_idx + 1) % len(self.prompts)
            self._cv.notify_all()
        name, text = self.prompts[self.prompt_idx]
        return f"robometer prompt {self.prompt_idx + 1}/{len(self.prompts)} {name}: {text[:60]}"

    def reset(self, frames) -> None:
        """A new take starts from ``frames`` (uint8 RGB list): the real history / warm window, or the reset frame."""
        with self._cv:
            self.take += 1
            self.frames = [np.ascontiguousarray(f, dtype=np.uint8).copy() for f in frames]
            self.t0 = len(self.frames)
            self.scores = {}
            self.inflight = None
            self._cv.notify_all()

    def push(self, frame) -> None:
        with self._cv:
            self.frames.append(np.ascontiguousarray(frame, dtype=np.uint8).copy())
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._stop, self.enabled = True, False
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._own_client and self._client is not None:
            self._client.close()
            self._client = None

    # -- worker ------------------------------------------------------------------------------------
    def _wanted(self) -> list[int]:
        """Prefix lengths still to score for the current prompt, newest first: the grid t0, t0+every, ... (the back-fill), plus the current
        length N once it is at least ``every`` frames past the newest scored one (the live reading)."""
        n_now, got = len(self.frames), self.scores.get(self.prompt_idx, {})
        if n_now < max(1, self.t0):
            return []
        cand = set(range(max(1, self.t0), n_now + 1, self.every))
        if not got or n_now - max(got) >= self.every:
            cand.add(n_now)
        return sorted((n for n in cand if n not in got), reverse=True)

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._stop and not (self.enabled and self.error is None and self._wanted()):
                    self._cv.wait(timeout=0.5)
                if self._stop:
                    return
                n, pidx, take = self._wanted()[0], self.prompt_idx, self.take
                idx = prefix_indices(n, self.window)
                clip = np.stack([self.frames[i] for i in idx])
                text = self.prompts[pidx][1]
                self.inflight = n
            t = time.perf_counter()
            try:
                res = self._client.score([(clip, text)])[0]
                p, s = float(res["progress"][-1]), float(res["success"][-1])
            except Exception as e:                                # noqa: BLE001  the panel shows it, the teleop keeps running
                with self._cv:
                    self.error, self.inflight = f"{type(e).__name__}: {e}", None
                continue
            with self._cv:
                self.inflight = None
                self._times = (self._times + [time.perf_counter() - t])[-8:]
                if take == self.take:                             # the take may have been reset while the model was busy
                    self.scores.setdefault(pidx, {})[n] = (p, s)

    def wait_idle(self, timeout: float = 120.0) -> bool:
        """Block until nothing is left to score (headless scripts); False on timeout or error."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._cv:
                if self.error is not None or not self.enabled:
                    return False
                if not self._wanted() and self.inflight is None:
                    return True
            time.sleep(0.05)
        return False

    # -- readout -----------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._cv:
            sc = dict(self.scores.get(self.prompt_idx, {}))
            ns = sorted(sc)
            P = [sc[n][0] for n in ns]
            S = [sc[n][1] for n in ns]
            R = ([0.0] + [P[i] - P[i - 1] for i in range(1, len(P))]) if P else []
            name, text = self.prompts[self.prompt_idx]
            return dict(enabled=self.enabled, backend=self.backend, error=self.error, prompt=name, text=text,
                        prompt_idx=self.prompt_idx, n_prompts=len(self.prompts), n_frames=len(self.frames), t0=self.t0,
                        n=ns, progress=P, success=S, reward=R, threshold=self.thr, pending=len(self._wanted()),
                        inflight=self.inflight, latency=(float(np.mean(self._times)) if self._times else None))

    def dump(self) -> dict:
        """All scores of the take for every prompt (headless summaries)."""
        with self._cv:
            return {self.prompts[k][0]: {"text": self.prompts[k][1], "n": sorted(v), "progress": [round(v[n][0], 4) for n in sorted(v)],
                                         "success": [round(v[n][1], 4) for n in sorted(v)]} for k, v in self.scores.items()}

    def panel(self, height: int, width: int = 300) -> np.ndarray | None:
        """BGR panel for hstack next to the teleop view; None while the advisor is off."""
        if not self.enabled and self.error is None:
            return None
        sn = self.snapshot()
        img = np.full((height, width, 3), _BG, np.uint8)
        y = 18
        # CHANGED (2026-11-12, branch reward): name a fine-tuned checkpoint (a checkpoint-<step> dir of rl/reward/robometer_ft/train_lora.py)
        # by its run / step instead of claiming zero-shot
        mp = getattr(self, "model", "?").rstrip("/").split("/")
        title = (f"ROBOMETER LoRA {mp[-2][:22]}/{mp[-1].replace('checkpoint-', 'step ')}" if mp[-1].startswith("checkpoint-")
                 else "ROBOMETER-4B zero-shot")
        cv2.putText(img, f"{title} [{sn['backend']}]", (8, y), _F, 0.42, _FG, 1)
        y += 18
        cv2.putText(img, f"prompt {sn['prompt_idx'] + 1}/{sn['n_prompts']}: {sn['prompt']}", (8, y), _F, 0.42, _ORANGE, 1)
        for line in textwrap.wrap(sn["text"], 46)[:7]:
            y += 14
            cv2.putText(img, line, (8, y), _F, 0.36, _DIM, 1)
        if sn["error"]:
            y += 22
            for line in textwrap.wrap("SERVER ERROR: " + sn["error"], 40)[:4]:
                cv2.putText(img, line, (8, y), _F, 0.38, _RED, 1)
                y += 14
        P, S, R = sn["progress"], sn["success"], sn["reward"]
        y += 24
        if P:
            cv2.putText(img, f"progress {P[-1]:.2f}", (8, y), _F, 0.62, _BLUE, 2)
            cv2.rectangle(img, (150, y - 14), (width - 12, y), (70, 70, 70), 1)
            cv2.rectangle(img, (150, y - 14), (150 + int((width - 162) * min(max(P[-1], 0.0), 1.0)), y), _BLUE, -1)
            y += 22
            ok = S[-1] >= sn["threshold"]
            cv2.putText(img, f"success  {S[-1]:.2f}" + ("   SUCCESS" if ok else ""), (8, y), _F, 0.55, _GREEN if ok else _ORANGE, 2 if ok else 1)
            y += 20
            cv2.putText(img, f"reward {R[-1]:+.3f}   return {P[-1] - P[0]:+.3f}", (8, y), _F, 0.5, _GREEN if R[-1] > 0 else (_RED if R[-1] < 0 else _FG), 1)
            y += 14
            cv2.putText(img, "reward = progress diff. of last 2 scored prefixes", (8, y), _F, 0.3, _DIM, 1)
        else:
            cv2.putText(img, "waiting for the first score ...", (8, y), _F, 0.5, _FG, 1)
        # curves over the take: x = prefix length (frames), progress blue, success orange, dashed threshold, white line = where teleop starts
        top, bot, left, right = y + 14, height - 86, 30, width - 12
        if bot - top > 40:
            cv2.rectangle(img, (left, top), (right, bot), (70, 70, 70), 1)
            n_max = max(sn["n_frames"], sn["t0"] + 1, 2)
            xs = lambda n: int(left + (right - left) * n / (n_max - 1))
            ys = lambda v: int(bot - (bot - top) * min(max(v, 0.0), 1.0))
            for v in (0.0, 0.5, 1.0):
                cv2.putText(img, f"{v:.1f}", (2, ys(v) + 4), _F, 0.3, _DIM, 1)
            for xx in range(left, right, 8):
                cv2.line(img, (xx, ys(sn["threshold"])), (min(xx + 3, right), ys(sn["threshold"])), (90, 90, 90), 1)
            cv2.line(img, (xs(sn["t0"] - 1), top), (xs(sn["t0"] - 1), bot), (200, 200, 200), 1)
            for series, col in ((S, _ORANGE), (P, _BLUE)):
                pts = np.array([[xs(n - 1), ys(v)] for n, v in zip(sn["n"], series)], np.int32)
                if len(pts) > 1:
                    cv2.polylines(img, [pts], False, col, 2)
                for p_ in pts[-1:]:
                    cv2.circle(img, tuple(int(c) for c in p_), 3, col, -1)
            cv2.putText(img, "frames of the take (white line: teleop starts)", (left, bot + 11), _F, 0.3, _DIM, 1)
            # reward bars under the curves
            base, half = height - 44, 16
            cv2.line(img, (left, base), (right, base), (70, 70, 70), 1)
            for n, r in zip(sn["n"][1:], R[1:]):
                x0 = xs(n - 1)
                h = int(half * min(abs(r) / 0.25, 1.0))
                cv2.rectangle(img, (x0 - 1, base - h if r > 0 else base), (x0 + 1, base if r > 0 else base + h), _GREEN if r > 0 else _RED, -1)
            cv2.putText(img, "reward per scored prefix (bar = +-0.25)", (left, height - 20), _F, 0.3, _DIM, 1)
        lat = "" if sn["latency"] is None else f"{sn['latency']:.2f}s/q "
        cv2.putText(img, f"scored {len(P)} pend {sn['pending']} {lat}| m on/off  {getattr(self, 'prompt_key', 'p')} prompt",   # CHANGED (2026-11-12)
                    (8, height - 6), _F, 0.3, _DIM, 1)
        return img
