"""zeroshot.py [--model Qwen/Qwen3-VL-4B-Instruct] (2026-12-07): the UNTRAINED VLM on the 300-clip test set. ~/venvs/sam3_est python.
Per clip the 2 most suspicious moments (cand.json peaks p), 8 CONSECUTIVE frames each (p-3 .. p+4), each a 56-px crop that follows the T, as 8 separate 448-px images (not the video mode: it merges frame pairs).
One yes/no question; the score of a window = log P(bad answer) - log P(good answer) at the first answer token; the score of a clip = the larger of its two.
Three wordings, fixed before the first run and all reported (choosing one on the test set would flatter it):  direct | detail (names the failures and what is normal) | inverse (asks whether it is fine)
  -> outputs/vlm_testset_20261207/zeroshot/<model>.json  {prompt: {id: [w1, w2]}}; report.py reads it"""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ood.vlm.sheets import V, crop, un
SCENE = "These are 8 consecutive frames, 0.1 s apart, from a camera looking straight down at a table. Two robot grippers with orange tips push a pink T-shaped block. The real block is rigid. "
PROMPTS = {
    "direct": (SCENE + "Does the block ever deform, lose a part, or jump to a different orientation between two frames? Answer with one word: Yes or No.", "Yes", "No"),
    "detail": (SCENE + "The frames come from a simulator that sometimes breaks the block. Broken means: the block bends or melts, one of its arms gets shorter or disappears, or from one frame to the next the long bar and the stem swap roles so that the T suddenly "
               "points another way. Normal means: it stays a T with straight arms and turns or slides a little from frame to frame; a gripper may cover part of it. Is the block broken in any of the frames? Answer with one word: Yes or No.", "Yes", "No"),
    "inverse": (SCENE + "Is the block the same rigid, undamaged T in all 8 frames, moving only a little from each frame to the next? Answer with one word: Yes or No.", "No", "Yes"),
}


def windows(c, T):
    for p in (c["peaks"] * 2)[:2]:
        a = int(np.clip(p - 3, 0, max(0, T - 8))); yield [min(a + k, T - 1) for k in range(8)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct"); ap.add_argument("--px", type=int, default=448); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--n", type=int, default=0); a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    pr = AutoProcessor.from_pretrained(a.model); net = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval(); tok = pr.tokenizer; tok.padding_side = "left"
    ids = lambda w: sorted({t[0] for x in (w, w.lower(), w.upper(), " " + w) if len(t := tok.encode(x, add_special_tokens=False)) == 1}); C = json.load(open(V / "testset.json")); C = C[:a.n] if a.n else C
    jobs = []
    for c in C:
        z = np.load(V / f"testset/{c['id']}.npz"); fr, m = z["frames"], un(z["masks"]); jobs += [(c["id"], j, [Image.fromarray(crop(fr[t], m[t], px=a.px)) for t in w]) for j, w in enumerate(windows(c, len(fr)))]
    out = {}; say = {}
    for name, (q, bad, good) in PROMPTS.items():
        B, G = ids(bad), ids(good); R = out[name] = {c["id"]: [None, None] for c in C}; t0 = time.time(); mass = []; say[name] = {}
        for k in range(0, len(jobs), a.batch):
            b = jobs[k:k + a.batch]; msg = [[dict(role="user", content=sum(([dict(type="text", text=f"Frame {i + 1}:"), dict(type="image", image=im)] for i, im in enumerate(ims)), []) + [dict(type="text", text=q)])] for _, _, ims in b]
            x = pr(text=[pr.apply_chat_template(t, tokenize=False, add_generation_prompt=True) for t in msg], images=[im for _, _, ims in b for im in ims], padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                lp = net(**x, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            pb, pg = lp[:, B].logsumexp(-1), lp[:, G].logsumexp(-1); mass += (pb.exp() + pg.exp()).tolist()
            for (i, j, _), s in zip(b, (pb - pg).tolist()):
                R[i][j] = round(s, 4)
            if k == 0:
                print(name, "tokens per window", x["input_ids"].shape[1], "bad ids", B, "good ids", G, "top:", [tok.decode([t]) for t in lp[0].topk(4).indices.tolist()], flush=True)
        print(name, f"{time.time() - t0:.0f} s for {len(jobs)} windows | yes/no mass: min {min(mass):.3f} median {np.median(mass):.3f} | windows called bad {sum(v > 0 for r in R.values() for v in r)}", flush=True)
    d = V / "zeroshot"; d.mkdir(exist_ok=True); (d / f"{a.model.split('/')[-1]}{'_part' if a.n else ''}.json").write_text(json.dumps(out)); print(f"peak GPU {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
