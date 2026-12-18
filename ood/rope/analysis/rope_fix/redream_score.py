"""redream_score.py: the reward model's S at the original fire frame (same prefix clip as the RL) on each re-dream file -> printed + res/redream/<file>.S.json"""
import json, sys, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from rm_score import prefix_idx, TASK
sys.path.insert(0, "/home/yiru/Documents/interactive_world_sim"); from rl.reward.protocol import FoundationRewardClient
cl = FoundationRewardClient(os.environ.get("ROPE_RM_SOCK", "/tmp/claude-1000/rm_rope_fix.sock"), request_timeout=3600)
for f in sys.argv[1:]:
    z = np.load(f); F, fire = z["frames"], z["fire"]; out = {}
    for dt in (0, 4, 8):
        res = cl.score([(F[j][prefix_idx(int(fire[j]) + dt + 1)], TASK) for j in range(len(F)) if fire[j] + dt < F.shape[1]])
        out[dt] = [float(r["success"][-1]) for r in res]
    json.dump(out, open(f.replace(".npz", ".S.json"), "w"))
    print(Path(f).name, " ".join(f"fire+{dt}: S>=0.9 {sum(s >= .9 for s in v)}/{len(v)}" for dt, v in out.items()), flush=True)
