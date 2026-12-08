"""Check that every package this repository uses resolves inside this repository (run after `source env.sh`)."""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
bad = 0
for m in ("interactive_world_sim", "gym_aloha", "env.wm_core", "env.gym_utils", "rl.dice.agents", "rl.dice.mp", "rl.reward.tracker", "collect",
          "sim.robotwin.spec", "robotwin_collect", "agent.finetune.train_distill_residual_flow_agent", "model.rl.distill_residual_rl"):
    spec = importlib.util.find_spec(m)
    where = None if spec is None else (spec.origin or next(iter(spec.submodule_search_locations or []), None))
    ok = where is not None and Path(where).resolve().is_relative_to(REPO)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {m:55s} {where}")
sys.exit(bool(bad))
