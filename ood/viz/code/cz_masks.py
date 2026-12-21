"""cz_masks.py (2026-12-21): SAM3 0/1 masks of the T for the 264 recorded PushT dreams of "Stay in Your Comfort Zone" (interactive_world_sim
outputs/12-17/comfort_zone_pusht/pusht; BC / lambda 0 / lambda 10, 88 each, 401 frames), so that our checks and the ASM energy can be compared on
IDENTICAL rollouts (user 12-21: "开始吧 ... 先完成这部分").  Same segmentation as the real calibration masks: ood/mask_data.py _run
(Sam3Labeler tile 3, "pink block", score 0.05, frames in random order).  frames_clean = the dream without the drawn goal outline.
Python: ~/venvs/sam3_est.  -> res/cz_masks/<id>.npz (M packbits (401,128,16), S score), res/cz_index.json"""
import glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
REPO = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(REPO)); O = Path(__file__).resolve().parents[1]
P = Path("/home/yiru/Documents/interactive_world_sim/outputs/12-17/comfort_zone_pusht/pusht"); (O / "res/cz_masks").mkdir(exist_ok=True)
metas = sorted(P.glob("*/*/*/*/meta.json")); idx = []
for k, m in enumerate(metas):
    j = json.loads(m.read_text())
    idx.append(dict(id=f"e{k:03d}", dir=str(m.parent), method=j["method"], squeezed=bool(j["squeezed"]), t_first=int(j["squeeze_t_first"]),
                    squeezed_full=bool(j["squeezed_full_episode"]), t_first_full=int(j["squeeze_t_first_full"]), first_success=j.get("first_success_step"), success=bool(j["success"])))
json.dump(idx, open(O / "res/cz_index.json", "w"), indent=1); print(len(idx), "episodes", flush=True)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
from ood.sam3_labeler import Sam3Labeler
w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]; lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt="pink block")
t0 = time.time(); rng = np.random.default_rng(0); todo = [e for e in idx if not (O / f"res/cz_masks/{e['id']}.npz").exists()]
with ThreadPoolExecutor(12) as ex:
    for g in range(0, len(todo), 8):                     # 8 episodes at a time, frames shuffled among them like _run
        ch = todo[g:g + 8]; fr = [np.stack(list(ex.map(rd, sorted(glob.glob(e["dir"] + "/frames_clean/*.png"))))) for e in ch]; F = np.concatenate(fr)
        M = np.zeros((len(F), 128, 16), np.uint8); S = np.zeros(len(F), np.float32); perm = rng.permutation(len(F))
        for b in range(0, len(F), 36):
            ix = perm[b:b + 36]; m, s = lab.masks_batch([np.ascontiguousarray(F[i]) for i in ix]); M[ix] = np.packbits(m > 0, axis=-1); S[ix] = s
        o = 0
        for e, f in zip(ch, fr): np.savez_compressed(O / f"res/cz_masks/{e['id']}.npz", M=M[o:o + len(f)], S=S[o:o + len(f)]); o += len(f)
        print(f"{g + len(ch)}/{len(todo)} episodes, {time.time() - t0:.0f} s", flush=True)
