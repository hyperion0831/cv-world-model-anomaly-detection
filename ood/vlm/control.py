"""control.py [--model ..] (2026-12-07): is the zero-shot VLM really looking, and at what? (prompt 'detail' and 'direct', same input as zeroshot.py)
  gross    positive control: 20 intact windows whose last 4 frames are replaced by frames with the T painted out (the block vanishes)  -> must be called bad
  before   the same 91 swap clips, 8 frames that END 3 steps before the swap: same policy, same start, T still whole -> should score lower than the swap itself; if not, the score follows the pose / the grippers, not the swap
  freeze   the swap window with every frame = its first                                                                  -> should score lowest
and what the model says in words about a few windows."""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ood.vlm.sheets import V, crop, un
from ood.vlm.zeroshot import PROMPTS, SCENE, windows
from ood.vlm.report import auc

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct"); a = ap.parse_args()
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
pr = AutoProcessor.from_pretrained(a.model); net = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval(); tok = pr.tokenizer; tok.padding_side = "left"
C = json.load(open(V / "testset.json")); P = {k: PROMPTS[k] for k in ("direct", "detail")}; ids = lambda w: sorted({t[0] for x in (w, w.lower(), w.upper(), " " + w) if len(t := tok.encode(x, add_special_tokens=False)) == 1})
inp = lambda L, q: pr(text=[pr.apply_chat_template([dict(role="user", content=sum(([dict(type="text", text=f"Frame {i + 1}:"), dict(type="image", image=im)] for i, im in enumerate(ims)), []) + [dict(type="text", text=q)])], tokenize=False, add_generation_prompt=True) for ims in L], images=[im for ims in L for im in ims], padding=True, return_tensors="pt").to("cuda")


def score(W, name):
    q, bad, good = P[name]; out = []
    for k in range(0, len(W), 4):
        with torch.inference_mode():
            lp = net(**inp(W[k:k + 4], q), logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        out += (lp[:, ids(bad)].logsumexp(-1) - lp[:, ids(good)].logsumexp(-1)).tolist()
    return np.array(out)


ims = lambda fr, m, w: [Image.fromarray(crop(fr[t], m[t], px=448)) for t in w]; swap, before, freeze, good, gross, hid = [], [], [], [], [], []
for c in C:
    z = np.load(V / f"testset/{c['id']}.npz"); fr, m = z["frames"], un(z["masks"]); T = len(fr)
    if c["kind"] == "互换":
        import ood.rigid_check as rc
        ang = rc.check(fr, m)["ang"]; d = np.abs((np.diff(ang) + 180) % 360 - 180); j = int(d.argmax()) + 1                  # the step of the swap
        if d.max() < 60 or j < 11 or j + 5 > T:
            continue
        swap.append(ims(fr, m, range(j - 3, j + 5))); before.append(ims(fr, m, range(j - 10, j - 2))); freeze.append([swap[-1][0]] * 8); hid.append(c["id"])
    elif c["label"] == "intact" and len(good) < 20:
        w = list(next(windows(c, T))); good.append(ims(fr, m, w)); b = []
        for t in w[4:]:
            x = cv2.inpaint(fr[t], cv2.dilate(m[t].astype(np.uint8), np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA); b.append(Image.fromarray(crop(x, m[t], px=448)))
        gross.append(good[-1][:4] + b)
print(a.model, "| swap clips used", len(hid))
for n in P:
    s = {k: score(W, n) for k, W in (("swap", swap), ("before", before), ("freeze", freeze), ("intact", good), ("gross", gross))}
    print(f"{n:7s} median score " + " ".join(f"{k} {np.median(v):.2f}" for k, v in s.items()) + f" | called bad: gross {(s['gross'] > 0).sum()}/{len(gross)} swap {(s['swap'] > 0).sum()}/{len(swap)} | AUC gross vs the same intact {auc(s['gross'], s['intact']):.2f}, swap vs before {auc(s['swap'], s['before']):.2f} (swap higher in {(s['swap'] > s['before']).sum()}/{len(swap)}), before vs intact {auc(s['before'], s['intact']):.2f}, swap vs freeze {auc(s['swap'], s['freeze']):.2f}", flush=True)
q = SCENE + "Describe what happens to the pink block from frame 1 to frame 8: its shape and the direction it points. Then say whether a rigid block could move like this."
by = {c["id"]: c for c in C}
for i in (hid[0], "v251", "v380"):
    if i in by:
        c = by[i]; z = np.load(V / f"testset/{i}.npz"); fr, m = z["frames"], un(z["masks"]); w = list(windows(c, len(fr)))[1 if i == "v380" else 0]; x = inp([ims(fr, m, w)], q)
        with torch.inference_mode():
            g = net.generate(**x, max_new_tokens=170, do_sample=False)
        print(f"--- {i} ({c['kind']}):", tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True).replace("\n", " "), flush=True)
