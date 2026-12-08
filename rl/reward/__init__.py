"""Foundation reward model interface (2026-09-26, user decision).

A zero-shot, off-the-shelf reward model (Robometer-4B or anything with the same
"frames + task text -> per-frame progress / success" surface) can replace the env's own
reward, selected per run by the env cfg key ``reward_source``:

    env.specific.reward_source: cv          # PushT default: the CV labeler (unchanged)
    env.specific.reward_source: none        # RoboTwin default: no reward (unchanged)
    env.specific.reward_source: foundation  # the model behind foundation_reward.socket
    env.specific.foundation_reward:
      socket: /tmp/foundation_reward.sock   # unix socket the server listens on
      task: "push the T block onto the outline"   # the language instruction (REQUIRED)
      query_every: 4                        # env steps per query; set = act_steps (one chunk)
      window: 16                            # frames per query, uniformly over the episode prefix
      success_bonus: 0.0                    # added at the env's success signal (optional)
      success_threshold: null               # RoboTwin: success head >= thr ends the episode

The model runs in ITS OWN process and environment (Robometer needs torch 2.8 / py3.10,
which the iws env cannot import); `rl/reward/robometer_server.py` is that process,
`rl/reward/protocol.py` the wire format shared by both sides, `rl/reward/tracker.py` the
per-episode bookkeeping the env wrappers call (`FoundationRewardTracker`).

Reward semantics (`tracker.py`): the model scores the episode prefix every `query_every`
steps and on the terminal step; the reward credited to that step is the progress
DIFFERENCE since the previous query (potential-based shaping, telescopes to
P_T - P_0 over the episode), every other step's reward is 0. The env's success/done rule
is untouched for PushT (CV box criterion); RoboTwin, which has no success signal of its
own, may end the episode on the model's success head (`success_threshold`).
"""
from rl.reward.protocol import FoundationRewardClient, FoundationRewardError, serve
from rl.reward.tracker import FoundationRewardTracker, build_tracker

__all__ = ["FoundationRewardClient", "FoundationRewardError", "FoundationRewardTracker",
           "build_tracker", "serve"]
