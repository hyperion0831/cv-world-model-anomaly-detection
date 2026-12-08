#!/usr/bin/env python
"""bake_banks.py (2026-12-01) -- the two start banks of the rope RL, from starts_eval25.json with rl.dice.yam_rope_wm_wrapper.bake_yam_bank
(one draw per start: the latents of the episode's 9 REAL first frames + their achieved fingertip positions):
    <out>/train20   the 20 demo starts (start_id 0-19) = the RL's training starts (env.specific.start_bank)
    <out>/eval25    those 20 + the 5 starts no demo used (u0-u4): the evaluation's starts, in this order
A bank is tied to the world-model checkpoint it was encoded with (its sha256 is checked when the env loads the bank).
usage (iws python): bake_banks.py [--out $ROPE_RL_DIR/banks] [--wm_ckpt W --run_cfg R --data D]   (defaults: paths.py)"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from rl.dice.yam_rope import paths as RP                      # noqa: E402
from rl.dice.yam_rope_wm_wrapper import bake_yam_bank         # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out", default=str(RP.RL_DIR / "banks")); ap.add_argument("--wm_ckpt", default=str(RP.WM_CKPT))
ap.add_argument("--run_cfg", default=str(RP.WM_CFG)); ap.add_argument("--data", default=str(RP.DATA)); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
starts = json.load(open(RP.STARTS_EVAL))["starts"]
for name, sub in (("train20", [s for s in starts if s["set"] == "train"]), ("eval25", starts)):
    out = Path(a.out) / name
    assert not (out / "manifest.json").exists(), f"{out}/manifest.json exists (a bank is never rewritten in place)"
    print(f"[bake_banks] {name}: {len(sub)} starts -> {bake_yam_bank(sub, a.data, out, a.wm_ckpt, a.run_cfg, a.device)}", flush=True)
