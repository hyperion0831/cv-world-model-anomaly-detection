"""DICE-RL integration for the IWS PushT task.

=== REFERENCE === external/dice-rl  (real-stanford/dice-rl, "From Prior to Pro: Efficient
Skill Mastery via Distribution Contractive RL Finetuning", ICML 2026, arXiv 2603.10263)

DESIGN CONSTRAINT: external/dice-rl is READ-ONLY. Nothing in this package edits it.

That is achievable because their launcher is a thin hydra shell:

    script/run.py:  cls = hydra.utils.get_class(cfg._target_);  cls(cfg).run()
    config_path is documented as "possibly overwritten by --config-path"
    env/gym_utils/wrapper/__init__.py: wrapper_dict is a plain module-level dict

so three additive moves are enough, none of which touches their tree:

  1. our own cfg directory, passed with --config-path
  2. ``_target_`` pointing at a subclass of theirs in ``rl.dice.agents``
  3. that subclass imports ``rl.dice.register``, whose import side effect inserts our
     env wrapper into their ``wrapper_dict``

Layout::

    convert.py    66 collected episodes -> train.npz + normalization.npz, their schema
    wrapper.py    the MuJoCo task in their {rgb, state} observation format
    wm_env.py     the world-model env's shared skeleton (both domains); env/wm_core.py is the inference
    wm_wrapper.py / robotwin_wm_wrapper.py   the PushT / RoboTwin world-model envs (thin subclasses)
    pusht_{estimator,reward}.py / robotwin_{estimator,reward}.py   the two domains' state estimators and rewards
    wm_batch.py / wm_rollout.py   cross-env batching of the world-model calls (venv / evaluators)
    register.py   the wrapper_dict injection
    agents.py     the ``_target_`` entry points (no behaviour of their own)
    cfg/          our hydra configs, copied from theirs and re-dimensioned

See README.md for what was copied verbatim and what had to change.
"""
