"""Insert our env wrapper into DICE-RL's registry, by import side effect.

=== REFERENCE === external/dice-rl/env/gym_utils/wrapper/__init__.py:11-20 ``wrapper_dict``

That is a plain module-level dict, and ``make_async``'s ``env_type: pusht`` branch looks
wrappers up in it by name (their ``__init__.py:86-88``). So a wrapper can be added from
outside without editing their file — which is the whole reason this package can treat
external/dice-rl as read-only.

Importing this module is enough. ``rl.dice.agents`` does it, and the hydra ``_target_`` in
our configs points at those agents, so the registration always happens before their
``PreTrainAgent.__init__`` reaches ``make_async``.

Their own ``pusht_state`` / ``pusht_image`` entries are COMMENTED OUT upstream even though
the implementation files exist, so their shipped PushT path would raise KeyError as-is. We
do not fix that — we register under our own key and leave their tree untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

DICE_ROOT = Path(__file__).resolve().parent.parent.parent / "external" / "dice-rl"
if str(DICE_ROOT) not in sys.path:
    sys.path.insert(0, str(DICE_ROOT))

from env.gym_utils.wrapper import wrapper_dict     # noqa: E402  (theirs)

KEY = "iws_pusht_image"
ENV_ID = "iws-pusht-image-v0"


class _LazyIWSPushTImageWrapper:
    """Import-deferring stand-in for the wrapper_dict entry.

    Importing rl.dice.wrapper pulls in env.fast_executor -> gym_aloha -> dm_control,
    and under MUJOCO_GL=egl dm_control initializes an EGL display AT IMPORT
    (egl_renderer.py:73). An EGL display created in the parent does not survive
    AsyncVectorEnv's fork -- every worker then dies with EGL_BAD_ALLOC at
    eglCreateContext, and a fresh display cannot be created in the child either
    (measured; the driver state itself is poisoned). So the parent process must never
    import that chain. The gym id below already defers via its string entry point;
    this class defers the wrapper_dict path the same way. Our configs leave env_type
    unset, so this entry is never constructed in practice.
    """

    def __new__(cls, *args, **kwargs):
        from rl.dice.wrapper import IWSPushTImageWrapper
        return IWSPushTImageWrapper(*args, **kwargs)


# Idempotent: hydra + the async vector env can import this in several processes.
if not isinstance(wrapper_dict.get(KEY), type) \
        or wrapper_dict[KEY].__name__ != "_LazyIWSPushTImageWrapper":
    wrapper_dict[KEY] = _LazyIWSPushTImageWrapper

# The gym registry entry is what we actually use. Their `env_type: pusht` branch cannot
# serve us: its dummy env (their __init__.py:100-117) hardcodes state shape (2,) and rgb
# (96,96,3) for the 2-D gym PushT, and AsyncVectorEnv sizes its shared-memory buffers from
# it -- ours are (4,) and (3,128,128), so reset() fails with a broadcast error.
#
# The GENERIC branch (:199+) has no such dummy: it derives the spaces from `shape_meta`,
# `obs_dim` and `action_dim` in the config, and builds the env with gym.make(id). So we
# register the wrapper as an env id, leave `env_type` unset, and their code needs no change.
import gym                                                    # noqa: E402

# Their generic branch ends in an unconditional `import d4rl.gym_mujoco`
# (env/gym_utils/__init__.py:191-198): the dispatch is robomimic / "avoiding" in id /
# ELSE d4rl, so any other env id pulls in d4rl purely for its gym registrations. We use
# none of them, and d4rl drags in mujoco-py. Registering an empty module satisfies the
# import without installing it.
#
# This is deliberately a stub and not a silent one: if anything ever actually needs d4rl it
# will fail on a missing attribute here, loudly, rather than on a missing package.
import types                                                  # noqa: E402

for _name in ("d4rl", "d4rl.gym_mujoco"):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__doc__ = ("stub registered by rl/dice/register.py — dice-rl imports d4rl "
                      "unconditionally for env registrations we do not use")
        sys.modules[_name] = _m

# gym moved the registry from an object with `.env_specs` to a plain dict across versions;
# probe both rather than pin a gym version we do not control.
_reg = getattr(gym.envs.registry, "env_specs", gym.envs.registry)
if ENV_ID not in _reg:
    gym.register(id=ENV_ID, entry_point="rl.dice.wrapper:IWSPushTImageWrapper")

# The world-model twin, for finetuning INSIDE the dream (phase B). Same gym surface as
# the MuJoCo id above; the entry point loads the WM on first construction, so this id
# must only ever be built in-process (SyncVectorEnv) — see agents.py's make_async shim.
ENV_ID_WM = "iws-pusht-wm-v0"
if ENV_ID_WM not in _reg:
    gym.register(id=ENV_ID_WM, entry_point="rl.dice.wm_wrapper:IWSPushTWMWrapper")

# CHANGED (ADDED 2026-09-15): the RoboTwin adjust_bottle (ee8) world-model env. Same gym
# surface and the same in-process-only rule -- agents.py's make_async shim covers this id.
ENV_ID_ROBOTWIN_WM = "robotwin-ee8-wm-v0"
if ENV_ID_ROBOTWIN_WM not in _reg:
    gym.register(id=ENV_ID_ROBOTWIN_WM,
                 entry_point="rl.dice.robotwin_wm_wrapper:RoboTwinWMWrapper")

# CHANGED (ADDED 2026-11-26): the RoboTwin two-arm (bim8: lift_pot) world-model env (rl/dice/robotwin_bim8_wm_wrapper.py).
# Same gym surface and the same in-process-only rule.
ENV_ID_ROBOTWIN_BIM8_WM = "robotwin-bim8-wm-v0"
if ENV_ID_ROBOTWIN_BIM8_WM not in _reg:
    gym.register(id=ENV_ID_ROBOTWIN_BIM8_WM,
                 entry_point="rl.dice.robotwin_bim8_wm_wrapper:RoboTwinBim8WMWrapper")

# CHANGED (ADDED 2026-11-30): the YAM rope world-model env (rl/dice/yam_rope_wm_wrapper.py). Same gym surface, in-process only.
ENV_ID_YAM_ROPE_WM = "yam-rope-wm-v0"
if ENV_ID_YAM_ROPE_WM not in _reg:
    gym.register(id=ENV_ID_YAM_ROPE_WM, entry_point="rl.dice.yam_rope_wm_wrapper:YamRopeWMWrapper")

# CHANGED (ADDED 2026-12-06): the move_pillbottle_pad world-model env (rl/dice/mp_wm_wrapper.py). Same gym surface, in-process only.
ENV_ID_MP_WM = "mp-wm-v0"
if ENV_ID_MP_WM not in _reg:
    gym.register(id=ENV_ID_MP_WM, entry_point="rl.dice.mp_wm_wrapper:MpWMWrapper")

# CHANGED (ADDED 2026-09-27): the world-model env ids share one base class (rl/dice/wm_env.py); the
# make_async shim (agents.py) treats every one of them the same way (in-process, batched).
WM_ENV_IDS = (ENV_ID_WM, ENV_ID_ROBOTWIN_WM, ENV_ID_ROBOTWIN_BIM8_WM,   # CHANGED (2026-11-26): + bim8
              ENV_ID_YAM_ROPE_WM, ENV_ID_MP_WM)                       # CHANGED (2026-11-30): + yam rope; (2026-12-06): + mp


def make_wm_env(env_id: str, **kwargs):
    """Construct a world-model env of either domain directly (no gym.make wrappers): evaluators and
    collectors, which read the env's own attributes. kwargs = the cfg's env.specific block."""
    kwargs.pop("keep_clean_rgb", None)                 # a key that checkpoints of earlier runs carry; the wrappers no longer take it
    if env_id == ENV_ID_WM:
        from rl.dice.wm_wrapper import IWSPushTWMWrapper as cls
    elif env_id == ENV_ID_ROBOTWIN_WM:
        from rl.dice.robotwin_wm_wrapper import RoboTwinWMWrapper as cls
    elif env_id == ENV_ID_ROBOTWIN_BIM8_WM:            # CHANGED (ADDED 2026-11-26)
        from rl.dice.robotwin_bim8_wm_wrapper import RoboTwinBim8WMWrapper as cls
    elif env_id == ENV_ID_YAM_ROPE_WM:                 # CHANGED (ADDED 2026-11-30)
        from rl.dice.yam_rope_wm_wrapper import YamRopeWMWrapper as cls
    elif env_id == ENV_ID_MP_WM:                       # CHANGED (ADDED 2026-12-06)
        from rl.dice.mp_wm_wrapper import MpWMWrapper as cls
    else:
        raise KeyError(f"{env_id!r} is not a world-model env id {WM_ENV_IDS}")
    return cls(**kwargs)


__all__ = ["KEY", "ENV_ID", "ENV_ID_WM", "ENV_ID_ROBOTWIN_WM", "ENV_ID_ROBOTWIN_BIM8_WM", "ENV_ID_YAM_ROPE_WM", "ENV_ID_MP_WM",
           "WM_ENV_IDS", "make_wm_env"]
