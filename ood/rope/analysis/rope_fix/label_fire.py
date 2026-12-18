"""label_fire.py (2026-12-16): blind label set for 'is the reward model's success real?': the frame where the success head first reached 0.90
(score.json first_fire = the frame that ended the RL's training episode) of every episode of the 30 RL eval files (3 runs x 10 checkpoints,
seed 0) and of the BC (seeds 0, 1), plus 60 control crops of known label (yam_rope_rm_lora_20261130 clamp_states.json, 2 labellers +
adjudication: 30 with both clamps I, 30 with at least one not I). Same crop as that labelling (x 36..104, y 30..96 of the 128 px frame,
x3 cubic, x1.3 brightness, green ticks = clamp centres), shuffled (seed 1216), 30 per sheet, id only.
-> res/fire_label/sheet_NN.png, key.json (id -> source, episode, frame, group), ids.json (sheet -> ids)"""
import glob, json, random
from pathlib import Path
import numpy as np, cv2
O = Path(__file__).resolve().parents[1] / "res/fire_label"; O.mkdir(parents=True, exist_ok=True)
EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")
LR = Path("/home/yiru/Documents/interactive_world_sim/outputs/diagnostics/yam_rope_rm_lora_20261130")
X0, Y0, X1, Y1, S = 36, 30, 104, 96, 3


def crop(f, label):
    c = cv2.resize(f[Y0:Y1, X0:X1][:, :, ::-1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    c = np.clip(c.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    cv2.rectangle(c, (0, 0), (52, 15), (0, 0, 0), -1); cv2.putText(c, label, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
    for cx, txt in ((53, "L"), (83, "R")):
        x = (cx - X0) * S; cv2.line(c, (x, c.shape[0] - 7), (x, c.shape[0] - 1), (0, 255, 0), 2); cv2.putText(c, txt, (x - 4, c.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1, cv2.LINE_AA)
    c[:, :2] = 255; c[:2] = 255; return c


if __name__ == "__main__":
    items = []
    files = [(f"{Path(p).parent.name.replace('yam_rope_bc2000_bcw2.5_', '').split('_1')[0]}_{Path(p).stem.replace('.score', '')}", p) for p in sorted(glob.glob(str(EV / "yam_rope_*/step_*_s0.score.json"))) if "noebm_s42" not in p]
    files += [("bc_base_s0", str(EV / "bc_base_s0.score.json")), ("bc_base_s1", str(EV / "bc_base_s1.score.json"))]
    for name, p in files:
        fr = np.load(p.replace(".score.json", ".npz"))["frames"]
        for i, e in enumerate(json.load(open(p))["episodes"]):
            if e["first_fire"] > 0:
                items.append(dict(src=name, ep=i, t=int(e["first_fire"]), g="BC" if name.startswith("bc") else "RL", img=fr[i, e["first_fire"]]))
    cs = json.load(open(LR / "clamp_states.json")); ep = np.load(LR / "episodes.npz"); rng = random.Random(1216); pos, neg = [], []
    for n, v in cs.items():
        for k, (l, r) in enumerate(zip(v["left"], v["right"])):
            (pos if l == "I" and r == "I" else neg if "U" not in (l, r) else []).append((n, k, l, r))
    for n, k, l, r in rng.sample(pos, 30) + rng.sample(neg, 30):
        F = ep[n]; t = min(4 * k, len(F) - 1); items.append(dict(src=f"ctrl_{n}", ep=-1, t=t, g="CTRL", known=l + r, img=F[t]))
    rng.shuffle(items); key, ids = {}, {}
    for j in range(0, len(items), 30):
        cells = []
        for it in items[j:j + 30]:
            fid = f"F{len(key):03d}"; key[fid] = {k: v for k, v in it.items() if k != "img"}; cells.append(crop(it["img"], fid)); ids.setdefault(f"sheet_{j // 30:02d}", []).append(fid)
        while len(cells) % 6: cells.append(np.zeros_like(cells[0]))
        img = np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)]); cv2.imwrite(str(O / f"sheet_{j // 30:02d}.png"), img)
    json.dump(key, open(O / "key.json", "w"), indent=0); json.dump(ids, open(O / "ids.json", "w"), indent=0)
    print(len(items), "crops", len(ids), "sheets;", {g: sum(v["g"] == g for v in key.values()) for g in ("RL", "BC", "CTRL")})
