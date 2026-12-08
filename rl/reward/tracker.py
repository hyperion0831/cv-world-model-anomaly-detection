"""Per-episode bookkeeping for a foundation reward model, called by the env wrappers.

    tracker = build_tracker(reward_source, foundation_reward_cfg, allowed=("cv", "foundation"))
    ...                                   # None unless reward_source == "foundation"
    tracker.reset(frame0)                 # scores the start frame -> P_0
    reward, info = tracker.step(frame, done)   # 0.0 except on query steps: P_t - P_prev

Query schedule: every ``query_every`` env steps (set it to the policy's act_steps so a
query closes each chunk -- the multi-step wrapper sums per-step rewards over the chunk)
and on the terminal step, so the last progress increment is never dropped when an episode
ends inside a chunk.

Clip sent per query: ``window`` frames sampled uniformly over the episode prefix
[frame_0 .. frame_t] (first and last always included). Robometer is order-dependent and
trained on growing prefixes o_1:t, so the prefix, not a sliding window, is its regime.

The reward is the progress DIFFERENCE between consecutive queries (potential-based
shaping: the episode return telescopes to P_T - P_0 plus the optional ``success_bonus``).
``success_threshold`` (None = off) turns the model's success head into a success signal
the wrapper may end the episode on (RoboTwin has no success signal of its own; PushT keeps
the CV box criterion and ignores it for termination).

CHANGED (2026-10-30, mid-range bottle RL, user: "那我们先测试1吧" = a SPARSE Robometer reward): ``progress_scale``
multiplies the progress difference (default 1.0 = the reward above, bit-identical). 0 makes the reward sparse: every step
pays 0 and only the wrapper's ``success_bonus`` at the success-head query remains; the queries still run (the head needs them).

CHANGED (2026-11-02, bottle RL with the PushT reward form, user: "那我们就用P5结合pushT的reward设计先开始本地的RL训练"):
``reward_form`` "level" pays -(1 - P) for every env step since the previous query, all of it on the query step (a query closes
each chunk, so a chunk pays -query_every * (1 - P) of its end state), times ``progress_scale``; the PushT reward is likewise a
per-step cost of the current state with no success bonus. "increment" (the default) is the progress difference above, bit-identical.

CHANGED (2026-11-16, time-neutral reward test, user: "我希望先在本地测试1和2"): ``success_scale`` adds
success_scale * (S_t - S_prev) -- the increment of the success head's raw reading -- to the "increment" reward, so with no early end
(success_threshold null) an episode's return telescopes to progress_scale * (P_T - P_0) + success_scale * (S_T - S_0): the readings the
episode ENDS with, whenever they were reached; a reading that is lost again later is paid back. 0 (the default) = bit-identical.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from rl.reward.protocol import FoundationRewardClient, FoundationRewardError

__all__ = ["FoundationRewardTracker", "build_tracker", "parse_foundation_cfg", "DEFAULT_SOCKET"]

DEFAULT_SOCKET = "/tmp/foundation_reward.sock"
_KEYS = ("socket", "task", "query_every", "window", "success_bonus", "success_threshold", "connect_timeout",
         "progress_scale", "reward_form",   # CHANGED (2026-10-30): progress_scale; CHANGED (2026-11-02): reward_form
         "success_scale",   # CHANGED (2026-11-16): success_scale
         "request_timeout")   # CHANGED (2026-11-23): seconds a query may wait for the server (default 600 = the client's old fixed value)
REWARD_FORMS = ("increment", "level")   # CHANGED (2026-11-02)


def parse_foundation_cfg(cfg: Mapping[str, Any] | None) -> dict:
    """Plain-dict, type-checked view of ``env.specific.foundation_reward`` (a DictConfig arrives here)."""
    if cfg is None:
        raise ValueError("reward_source: foundation needs env.specific.foundation_reward: {task: ..., ...}")
    try:                                              # OmegaConf DictConfig -> dict, if that is what came
        from omegaconf import DictConfig, OmegaConf
        if isinstance(cfg, DictConfig):
            cfg = OmegaConf.to_container(cfg, resolve=True)
    except ImportError:                               # pragma: no cover
        pass
    d = dict(cfg)
    unknown = sorted(set(d) - set(_KEYS))
    if unknown:
        raise ValueError(f"foundation_reward: unknown keys {unknown}; known: {list(_KEYS)}")
    task = d.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("foundation_reward.task (the language instruction) is required and must be a non-empty string")
    out = dict(
        socket=str(d.get("socket") or DEFAULT_SOCKET),
        task=task,
        query_every=int(d.get("query_every", 4)),
        window=int(d.get("window", 16)),
        success_bonus=float(d.get("success_bonus", 0.0)),
        success_threshold=None if d.get("success_threshold") is None else float(d["success_threshold"]),
        connect_timeout=float(d.get("connect_timeout", 10.0)),
        progress_scale=float(d.get("progress_scale", 1.0)),   # CHANGED (2026-10-30): 0 = sparse (success bonus only)
        reward_form=str(d.get("reward_form", "increment")),   # CHANGED (2026-11-02): "level" = PushT form
        success_scale=float(d.get("success_scale", 0.0)),   # CHANGED (2026-11-16): weight of the success-head increment (0 = off)
        request_timeout=float(d.get("request_timeout", 600.0)),   # CHANGED (2026-11-23): 11-23 a GPU-5 server stall (80 s per clip) crashed a run at 600 s
    )
    if out["query_every"] < 1 or out["window"] < 1:
        raise ValueError(f"foundation_reward: query_every and window must be >= 1, got {out}")
    if out["success_scale"] and out["reward_form"] != "increment":   # CHANGED (2026-11-16)
        raise ValueError("foundation_reward.success_scale needs reward_form: increment")
    if out["reward_form"] not in REWARD_FORMS:   # CHANGED (2026-11-02)
        raise ValueError(f"foundation_reward.reward_form={out['reward_form']!r}; expected one of {list(REWARD_FORMS)}")
    return out


def prefix_indices(n: int, window: int) -> np.ndarray:
    """Indices of ``window`` frames spread uniformly over a prefix of length ``n`` (all if n <= window)."""
    if n <= window:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, window)).astype(int))


class FoundationRewardTracker:
    def __init__(self, client: FoundationRewardClient, task: str, query_every: int = 4, window: int = 16,
                 success_bonus: float = 0.0, success_threshold: float | None = None,
                 progress_scale: float = 1.0,   # CHANGED (2026-10-30): progress_scale
                 reward_form: str = "increment",   # CHANGED (2026-11-02): reward_form
                 success_scale: float = 0.0) -> None:   # CHANGED (2026-11-16): success_scale
        self.client = client
        self.task = str(task)
        self.query_every = int(query_every)
        self.window = int(window)
        self.success_bonus = float(success_bonus)
        self.success_threshold = None if success_threshold is None else float(success_threshold)
        self.progress_scale = float(progress_scale)   # CHANGED (2026-10-30)
        if reward_form not in REWARD_FORMS:   # CHANGED (2026-11-02)
            raise ValueError(f"reward_form={reward_form!r}; expected one of {list(REWARD_FORMS)}")
        self.reward_form = str(reward_form)
        self.success_scale = float(success_scale)   # CHANGED (2026-11-16): weight of S_t - S_prev in the "increment" reward
        self._t_query = 0                       # CHANGED (2026-11-02): env step of the last query
        self._frames: list[np.ndarray] = []
        self._t = 0
        self.progress = float("nan")            # P at the last query
        self.success_prob = float("nan")        # success head at the last query
        self.n_queries = 0

    # -- queries ---------------------------------------------------------------------------
    def _clip(self) -> np.ndarray:
        idx = prefix_indices(len(self._frames), self.window)
        return np.stack([self._frames[i] for i in idx], 0)

    def _query(self) -> tuple[float, float]:
        res = self.client.score([(self._clip(), self.task)])[0]
        prog, succ = res["progress"], res["success"]
        if prog.size == 0:
            raise FoundationRewardError("reward server returned an empty progress vector")
        self.n_queries += 1
        p = float(prog[-1])
        s = float(succ[-1]) if succ.size else float("nan")
        return p, s

    def _check_frame(self, frame: np.ndarray) -> np.ndarray:
        f = np.asarray(frame)
        if f.dtype != np.uint8 or f.ndim != 3 or f.shape[-1] != 3:
            raise ValueError(f"foundation reward frames must be uint8 HWC RGB, got {f.dtype} {f.shape}")
        return np.ascontiguousarray(f)

    # -- episode ---------------------------------------------------------------------------
    def reset(self, frame0: np.ndarray) -> dict:
        self._frames = [self._check_frame(frame0)]
        self._t = 0
        self._t_query = 0                       # CHANGED (2026-11-02)
        self.progress, self.success_prob = self._query()
        return self.info(queried=True, reward=0.0)

    def step(self, frame: np.ndarray, done: bool) -> tuple[float, dict]:
        """Append the frame reached by this step; return (reward, info) for it."""
        if not self._frames:
            raise RuntimeError("FoundationRewardTracker.step before reset")
        self._frames.append(self._check_frame(frame))
        self._t += 1
        queried = bool(done) or (self._t % self.query_every == 0)
        reward = 0.0
        if queried:
            prev = self.progress
            prev_s = self.success_prob   # CHANGED (2026-11-16)
            self.progress, self.success_prob = self._query()
            if self.reward_form == "level":   # CHANGED (2026-11-02): -(1 - P) for each step since the last query
                reward = float(self.progress_scale * -(self._t - self._t_query) * (1.0 - self.progress))
            else:
                reward = float(self.progress_scale * (self.progress - prev))   # CHANGED (2026-10-30): x 1.0 is exact
                if self.success_scale and np.isfinite(self.success_prob) and np.isfinite(prev_s):   # CHANGED (2026-11-16)
                    reward += float(self.success_scale * (self.success_prob - prev_s))
            self._t_query = self._t   # CHANGED (2026-11-02)
        return reward, self.info(queried=queried, reward=reward)

    @property
    def rm_success(self) -> bool:
        """Success head at the last query >= threshold (False when the threshold is off or NaN)."""
        return bool(self.success_threshold is not None and np.isfinite(self.success_prob)
                    and self.success_prob >= self.success_threshold)

    def info(self, queried: bool, reward: float) -> dict:
        return {"fr_progress": float(self.progress), "fr_success_prob": float(self.success_prob),
                "fr_success": self.rm_success, "fr_queried": bool(queried), "fr_reward": float(reward)}

    def close(self) -> None:
        self.client.close()


def build_tracker(reward_source: str, foundation_reward: Mapping[str, Any] | None,
                  allowed: tuple[str, ...]) -> FoundationRewardTracker | None:
    """None for the env's own reward; a connected tracker for ``foundation``; anything else raises.

    Connecting happens HERE, at env construction: a run whose server is down fails before
    the first rollout instead of training on zeros.
    """
    src = str(reward_source)
    if src not in allowed:
        raise ValueError(f"reward_source={src!r}; this env accepts {list(allowed)}")
    if src != "foundation":
        if foundation_reward is not None:
            raise ValueError(f"foundation_reward is set but reward_source={src!r}; drop one of them")
        return None
    c = parse_foundation_cfg(foundation_reward)
    client = FoundationRewardClient(c["socket"], connect_timeout=c["connect_timeout"],
                                    request_timeout=c["request_timeout"])   # CHANGED (2026-11-23): was the client's default 600 s
    return FoundationRewardTracker(client, task=c["task"], query_every=c["query_every"], window=c["window"],
                                   success_bonus=c["success_bonus"], success_threshold=c["success_threshold"],
                                   progress_scale=c["progress_scale"],   # CHANGED (2026-10-30)
                                   reward_form=c["reward_form"],   # CHANGED (2026-11-02)
                                   success_scale=c["success_scale"])   # CHANGED (2026-11-16)
