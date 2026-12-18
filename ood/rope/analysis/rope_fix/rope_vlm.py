"""rope_vlm.py [--model Qwen/Qwen3-VL-8B-Instruct] (2026-12-17): the untrained VLM as a broken-dream judge on the rope, on the same footing as
baselines.py: one 8-frame window = 8 full frames (128 px -> 448 px), one yes/no question, score = log P(bad answer) - log P(good answer) at
the first answer token. Three wordings fixed before the first run, all reported (as ood/vlm/zeroshot.py on PushT).
Windows: the 123 blind-labelled ones (ood_rope res/label/key.json); the 36 real calibration episodes and the 24 real val episodes in
non-overlapping 8-frame windows (t0 = 0, 8, ...): threshold = the 2nd-largest per-episode peak over the calibration episodes (the rule of
every other signal), false alarms = real val episodes with a window over it. ~/venvs/sam3_est python, GPU (8B: ~19 GB).
-> res/vlm/<model>.json {prompt: {"win": {id: s}, "cal": [episode peak], "val": [episode peak]}}; summary printed"""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from PIL import Image
import zarr
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN       # the split (CN.V.split) and the ood_rope paths, as baselines.py
from imagecodecs.numcodecs import register_codecs; register_codecs()
O = Path(__file__).resolve().parents[1]; OR = CN.OR; RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"
WK = json.load(open(OR / "res/label/key.json")); _, _, _, CAL = CN.V.split()


def frames(name):                                       # = baselines.frames
    if name.startswith("real_"):
        g = zarr.open(f"{RD}/{name[5:]}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; F = g["data"]["camera_0_color"][:]
        return [F[a:b] for a, b in zip(np.r_[0, e[:-1]], e)]
    return list(np.load(str(np.load(OR / f"res/masks/{name}.npz")["src"]))["frames"])
SCENE = ("These are 8 consecutive frames from a fixed camera above a table. Two black robot arms with white fingers hold a blue rope and press "
         "it into two small black clamps that are fixed to the table. The real rope is one continuous piece and the clamps never move. ")
PROMPTS = {
    "direct": (SCENE + "Does the rope ever break into separate pieces or disappear, or does a clamp move or vanish, between two frames? Answer with one word: Yes or No.", "Yes", "No"),
    "detail": (SCENE + "The frames come from a simulator that sometimes breaks the scene. Broken means: part of the rope vanishes, the rope splits into pieces "
               "with open table between them, the rope suddenly gets much shorter, or a clamp moves, melts or disappears. Normal means: the rope stays one "
               "piece (a gripper or a clamp may cover part of it) and bends smoothly as the arms move. Is the scene broken in any of the frames? Answer with one word: Yes or No.", "Yes", "No"),
    "inverse": (SCENE + "Is the rope one continuous piece, and are both clamps in place, in all 8 frames? Answer with one word: Yes or No.", "No", "Yes"),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct"); ap.add_argument("--px", type=int, default=448)
    ap.add_argument("--batch", type=int, default=4); a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    pr = AutoProcessor.from_pretrained(a.model); net = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    tok = pr.tokenizer; tok.padding_side = "left"
    ids = lambda w: sorted({t[0] for x in (w, w.lower(), w.upper(), " " + w) if len(t := tok.encode(x, add_special_tokens=False)) == 1})
    im = lambda f: Image.fromarray(np.ascontiguousarray(f)).resize((a.px, a.px), Image.BICUBIC)
    jobs = []                                                                       # (group, key, frames)
    cache = {}
    for i, k in WK.items():
        if k["src"] not in cache: cache[k["src"]] = frames(k["src"])
        F = cache[k["src"]][k["ep"]]; t0 = min(k["t0"], len(F) - 8); jobs.append(("win", i, [F[t] for t in range(t0, t0 + 8)]))
    RT = frames("real_train"); RV = frames("real_val")
    for grp, eps in (("cal", [e for e, c in zip(RT, CAL) if c]), ("val", RV)):
        for j, F in enumerate(eps):
            for t0 in range(0, len(F) - 7, 8): jobs.append((grp, (j, t0), [F[t] for t in range(t0, t0 + 8)]))
    print("windows", {g: sum(x[0] == g for x in jobs) for g in ("win", "cal", "val")}, flush=True)
    out = {}
    for name, (q, bad, good) in PROMPTS.items():
        B, G = ids(bad), ids(good); R = {"win": {}, "cal": {}, "val": {}}; t0 = time.time(); mass = []
        for k in range(0, len(jobs), a.batch):
            b = jobs[k:k + a.batch]
            msg = [[dict(role="user", content=sum(([dict(type="text", text=f"Frame {i + 1}:"), dict(type="image", image=im(f))] for i, f in enumerate(fs)), []) + [dict(type="text", text=q)])] for _, _, fs in b]
            x = pr(text=[pr.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msg], images=[im(f) for _, _, fs in b for f in fs], padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                lp = net(**x, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            pb, pg = lp[:, B].logsumexp(-1), lp[:, G].logsumexp(-1); mass += (pb.exp() + pg.exp()).tolist()
            for (g, key, _), s in zip(b, (pb - pg).tolist()):
                if g == "win": R["win"][key] = round(s, 4)
                else: R[g].setdefault(key[0], []).append(round(s, 4))
        res = {"win": R["win"], "cal": [max(v) for _, v in sorted(R["cal"].items())], "val": [max(v) for _, v in sorted(R["val"].items())]}
        out[name] = res; thr = sorted(res["cal"])[-2]
        print(f"{name}: {time.time() - t0:.0f} s | yes/no mass median {np.median(mass):.3f} | windows called bad at 0: {sum(v > 0 for v in res['win'].values())}/123 | "
              f"cal thr {thr:.2f}, real val eps over it {sum(v > thr for v in res['val'])}/{len(res['val'])}", flush=True)
    d = O / "res/vlm"; d.mkdir(exist_ok=True); (d / f"{a.model.split('/')[-1]}.json").write_text(json.dumps(out)); print(f"peak GPU {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
