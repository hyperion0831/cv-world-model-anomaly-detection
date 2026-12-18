"""label_fix.py (2026-12-17): blind label set for the RL runs WITH the fixes (run_rl_fix.sh V / VHD, seed 43) against the baseline of the same
seed (noebm_s43), same crop and protocol as label_fire.py (so the labels are comparable with L1 / L2 there). Items:
  FIRE  the first success-head fire (score.json first_fire) of every episode of V and VHD, checkpoints 2k-20k, eval seed 0
  END   the last frame (t = 200) of every episode of V, VHD and noebm_s43 at 4k, 8k, 12k, 16k, 20k: is the rope seated at the end?
  OLD   60 random noebm_s43 fires that L1 + L2 already labelled (both decided): ties the new labels to the old ones
  CTRL  the same 60 control crops as label_fire.py
shuffled (seed 1217), 30 per sheet, id only -> res/fix_label/sheet_NN.png, key.json, ids.json"""
import glob, json, random, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import label_fire as LF
O = Path(__file__).resolve().parents[1] / "res/fix_label"; O.mkdir(parents=True, exist_ok=True)
FX = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_fix_20261216/eval")
RUNS = {"fixV": FX / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828", "fixVHD": FX / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658",
        "noebm_s43": LF.EV / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346"}
END_STEPS = (4000, 8000, 12000, 16000, 20000)

if __name__ == "__main__":
    items = []
    for run, d in RUNS.items():
        for st in range(2000, 20001, 2000):
            p = d / f"step_{st}_s0.score.json"
            if not p.exists():
                print("missing", p); continue
            fr = np.load(str(p).replace(".score.json", ".npz"))["frames"]; src = f"{run}_step_{st}_s0"
            for i, e in enumerate(json.load(open(p))["episodes"]):
                if run != "noebm_s43" and e["first_fire"] > 0:
                    items.append(dict(src=src, ep=i, t=int(e["first_fire"]), g="FIRE", img=fr[i, e["first_fire"]]))
                if st in END_STEPS:
                    items.append(dict(src=src, ep=i, t=len(fr[i]) - 1, g="END", img=fr[i, -1]))
    old = json.load(open(LF.O / "key.json")); cons = json.load(open(LF.O / "consensus.json")); rng = random.Random(1217)
    cand = [i for i, k in old.items() if k["g"] == "RL" and k["src"].startswith("noebm_s43") and cons[i]["c"] in ("real", "false")]
    for i in rng.sample(cand, 60):
        k = old[i]; st = int(k["src"].split("step_")[1].split("_")[0]); fr = np.load(RUNS["noebm_s43"] / f"step_{st}_s0.npz")["frames"]
        items.append(dict(src=f"noebm_s43_step_{st}_s0", ep=k["ep"], t=k["t"], g="OLD", old_id=i, old=cons[i]["c"], img=fr[k["ep"], k["t"]]))
    ctrl = {i: k for i, k in old.items() if k["g"] == "CTRL"}; LR = LF.LR; ep = np.load(LR / "episodes.npz")
    for i, k in ctrl.items():
        items.append(dict(src=k["src"], ep=-1, t=k["t"], g="CTRL", known=k["known"], old_id=i, img=ep[k["src"][5:]][k["t"]]))
    rng.shuffle(items); key, ids = {}, {}
    for j in range(0, len(items), 30):
        cells = []
        for it in items[j:j + 30]:
            fid = f"G{len(key):04d}"; key[fid] = {k: v for k, v in it.items() if k != "img"}; cells.append(LF.crop(it["img"], fid)); ids.setdefault(f"sheet_{j // 30:02d}", []).append(fid)
        while len(cells) % 6: cells.append(np.zeros_like(cells[0]))
        cv2.imwrite(str(O / f"sheet_{j // 30:02d}.png"), np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)]))
    json.dump(key, open(O / "key.json", "w"), indent=0); json.dump(ids, open(O / "ids.json", "w"), indent=0)
    print(len(items), "crops", len(ids), "sheets;", {g: sum(v["g"] == g for v in key.values()) for g in ("FIRE", "END", "OLD", "CTRL")})
