"""bake_banks.py OUT_DIR BANK_SRC WM_CKPT RUN_CFG -- train20 (the 20 BC demo starts = the RL's starts) and eval25 (+ the 5 held-out
starts) mp start banks for mp-wm-v0 (rl/dice/mp_wm_wrapper.bake_mp_bank). iws python, from the repository root
(python -m rl.dice.mp.bake_banks ...; defaults in rl/dice/mp/paths.sh: MP_RL_DIR/banks MP_STARTS MP_WM_CKPT MP_WM_CFG)."""
import sys
from pathlib import Path
from rl.dice import mp_wm_wrapper as E
out, src, ck, rc = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
print(E.bake_mp_bank(src, out / "train20", ck, rc, split="train"))
print(E.bake_mp_bank(src, out / "eval25", ck, rc, split=None))
