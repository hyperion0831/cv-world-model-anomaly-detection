"""RL stack. Intentionally empty for now.

The environment it trains in lives in ``env/`` (``env.dream_env.DreamWMEnv``),
not here: RL and the evaluators drive the SAME environment object, so it cannot belong to
either stack. What belongs here is the DICE-RL bridge — dataset construction and
the trainer wiring — and it is not written yet.
"""
