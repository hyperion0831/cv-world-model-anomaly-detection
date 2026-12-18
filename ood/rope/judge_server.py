"""judge_server.py (2026-12-16) -- the rope dream detector as a server, for the rope RL in the world model.

User 12-16: "第一条开跑" (the rope RL where success = success head AND clamp verifier, the success must hold, and a detector alarm ends
the episode). The detector is the object-agnostic one of outputs/diagnostics/rope_fix_20261216 (detector_v2.py):
  AREA   1 - rope area / its median over the episode's first 5 frames          (SAM3 'blue rope', tile 3, score >= 0.3)
  CONN   rope pieces bridged only by occluders (arm + white fingers + clips, dilated 2 px): 1 - largest bridged group / all rope
         (SAM3 'black robot arm' >= 0.12, 'white plastic' >= 0.3, 'black clip' >= 0.3)
  DRIFT  vertical move of each clamp's SAM3 'black clip' instance (score >= 0.5, within 12 px of the clamp's place in the real data,
         static_map.npz) from the median of the episode's frames 0-2
This server only MEASURES each frame (stateless): rope area (px), conn, and the clamps' instance centroid y (NaN = not seen). The env
keeps the episode's references and the thresholds (interactive_world_sim rl/dice/yam_rope_wm_wrapper.py, RopeDetector).

Run with the SAM3 python:  ~/venvs/sam3_est/bin/python ood/rope/judge_server.py --socket /tmp/rope_judge.sock
Protocol (Unix socket, one persistent connection per env): request = 8-byte little-endian length + pickle {"frames": uint8 (n,128,128,3)
RGB}, best n = 9 consecutive frames of one episode (one canvas; see TILE); reply = the same framing, pickle {"area": (n,) float32, "conn": (n,) float32, "cy": (n,2) float32}. Requests that arrive within
BATCH_WAIT of each other run as one SAM3 batch (the env threads of a venv step in lockstep).
"""
from __future__ import annotations

import argparse, glob, os, pickle, queue, socket, struct, threading, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
W = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
K8 = np.ones((3, 3), bool)
MINPX, DIL = 6, 2                  # conn: pieces under 6 px are ignored; occluders dilated 2 px (rope_fix conn.py, D = 2)
BATCH_WAIT = 0.02
TILE = 9                           # frames per SAM3 canvas (3 x 3): a request is tiled on its own canvases, padded to a multiple of 9 --
                                   # SAM3's presence score is per canvas, so frames of other episodes on the same canvas shift the masks
                                   # (2-frame requests mixed 8 to a batch: conn |diff| p95 0.14 vs the offline masks); the env sends 9
                                   # consecutive frames of its own episode, the regime the thresholds were calibrated in


class Sam3:
    """SAM3 text-prompt masks, all instances: the tiling of rope_fix / ood_rope seg.py (k x k frames per 1008-px canvas)."""

    def __init__(self):
        from transformers import Sam3Model, Sam3Processor
        self.m = Sam3Model.from_pretrained(W, dtype=torch.bfloat16).to("cuda").eval()
        self.p = Sam3Processor.from_pretrained(W)

    @torch.no_grad()
    def run(self, frames, prompt, thr, R=128, k=3, keep=False, bs=4):   # bs = canvases per forward (4: ~half the memory of 8)
        S = 1008 // k; U, I = [], []
        for b0 in range(0, len(frames), bs * k * k):
            fr = frames[b0:b0 + bs * k * k]; cvs = []
            for i in range(0, len(fr), k * k):
                c = np.zeros((1008, 1008, 3), np.uint8)
                for j, im in enumerate(fr[i:i + k * k]):
                    r, cc = divmod(j, k); c[r * S:(r + 1) * S, cc * S:(cc + 1) * S] = cv2.resize(im, (S, S), interpolation=cv2.INTER_LINEAR)
                cvs.append(c)
            enc = self.p(images=cvs, text=[prompt] * len(cvs), return_tensors="pt")
            enc = {a: v.to("cuda") for a, v in enc.items() if isinstance(v, torch.Tensor)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.m(**enc)
            sc = out.pred_logits.float().sigmoid()
            if getattr(out, "presence_logits", None) is not None:
                sc = sc * out.presence_logits.float().sigmoid().reshape(-1, 1)
            bx = out.pred_boxes.float()
            ctr = torch.stack([(bx[..., 0] + bx[..., 2]) / 2, (bx[..., 1] + bx[..., 3]) / 2], -1).clamp(0, 1 - 1e-6)
            slot = (ctr[..., 1] * k).long() * k + (ctr[..., 0] * k).long()
            for c in range(len(cvs)):
                q = torch.where(sc[c] >= thr)[0]
                lg = F.interpolate(out.pred_masks[c, q].float()[:, None], size=(k * R, k * R), mode="bilinear", align_corners=False)[:, 0] if len(q) else None
                for j in range(min(k * k, len(fr) - c * k * k)):
                    r, cc = divmod(j, k); sel = (slot[c, q] == j).nonzero()[:, 0] if len(q) else []
                    u = np.zeros((R, R), bool); inst = []
                    for t in (sel.tolist() if len(q) else []):
                        mk = (lg[t, r * R:(r + 1) * R, cc * R:(cc + 1) * R] > 0).cpu().numpy(); u |= mk
                        if keep:
                            inst.append((float(sc[c, q[t]]), mk))
                    U.append(u); I.append(inst)
        return np.stack(U), I


def conn_frame(r, a, c):
    lab, n = ndi.label(r, K8)
    if n <= 1:
        return 0.
    sz = ndi.sum(r, lab, range(1, n + 1)); keep = [i + 1 for i in range(n) if sz[i] >= MINPX]
    if len(keep) <= 1:
        return 0.
    br = r | ndi.binary_dilation(a | c, iterations=DIL); bl, _ = ndi.label(br, K8)
    grp = {}
    for i in keep:
        g = int(np.bincount(bl[lab == i]).argmax()); grp[g] = grp.get(g, 0) + sz[i - 1]
    tot = sum(sz[i - 1] for i in keep)
    return float(1 - max(grp.values()) / tot)


class Judge:
    def __init__(self):
        self.sam = Sam3()
        lab = np.load(HERE / "static_map.npz")["lab"]
        self.anchors = [np.argwhere(lab == k).mean(0)[::-1] for k in range(1, int(lab.max()) + 1)]   # (x, y), 128 px

    def measure(self, frames):
        rope, _ = self.sam.run(frames, "blue rope", .3)
        clip256, ci = self.sam.run(frames, "black clip", .3, R=256, keep=True)
        arm, _ = self.sam.run(frames, "black robot arm", .12)
        white, _ = self.sam.run(frames, "white plastic", .3)
        clip = clip256.reshape(len(frames), 128, 2, 128, 2).any((2, 4))
        n = len(frames); area = rope.reshape(n, -1).sum(1).astype(np.float32)
        conn = np.array([conn_frame(rope[i], arm[i] | white[i], clip[i]) for i in range(n)], np.float32)
        cy = np.full((n, len(self.anchors)), np.nan, np.float32)
        for i, inst in enumerate(ci):
            pts = []
            for s, mk in inst:
                ys, xs = np.nonzero(mk)
                if s >= .5 and len(ys):
                    pts.append((xs.mean() / 2, ys.mean() / 2))
            for k, (ax, ay) in enumerate(self.anchors):
                if pts:
                    d = [np.hypot(x - ax, y - ay) for x, y in pts]; j = int(np.argmin(d))
                    if d[j] < 12:
                        cy[i, k] = pts[j][1]
        return dict(area=area, conn=conn, cy=cy)


def _recv(sock, n):
    b = bytearray()
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--socket", default="/tmp/rope_judge.sock"); a = ap.parse_args()
    judge = Judge(); judge.measure(np.zeros((2, 128, 128, 3), np.uint8))   # warm-up
    q: queue.Queue = queue.Queue()

    def serve(conn):
        try:
            while True:
                n = struct.unpack("<Q", _recv(conn, 8))[0]; req = pickle.loads(_recv(conn, n))
                ev = threading.Event(); box = {}; q.put((np.asarray(req["frames"], np.uint8), ev, box)); ev.wait()
                out = pickle.dumps(box["out"]); conn.sendall(struct.pack("<Q", len(out)) + out)
        except (ConnectionError, OSError):
            pass
        finally:
            conn.close()

    def worker():
        n_req = n_fr = 0; t_gpu = 0.; t_log = time.time()
        while True:
            items = [q.get()]; t_end = time.time() + BATCH_WAIT
            while True:
                try:
                    items.append(q.get(timeout=max(0., t_end - time.time())))
                except queue.Empty:
                    break
            pad = [np.concatenate([f, np.repeat(f[-1:], (-len(f)) % TILE, 0)]) for f, _, _ in items]
            fr = np.concatenate(pad); t0 = time.time()
            try:
                m = judge.measure(fr); err = None
                torch.cuda.empty_cache()           # give the cached blocks back: the GPU is shared with two RL runs and the reward server
            except Exception as e:   # noqa: BLE001 -- reply the error to every waiting env; the env raises it
                m, err = None, repr(e)
            t_gpu += time.time() - t0; n_req += len(items); n_fr += len(fr); o = 0
            for (f, ev, box), pf in zip(items, pad):
                box["out"] = {"error": err} if err else {k: v[o:o + len(f)] for k, v in m.items()}; o += len(pf); ev.set()
            if time.time() - t_log > 600:
                print(f"[judge] {time.strftime('%m-%d %H:%M:%S')} last 10 min: {n_req} requests, {n_fr} frames, SAM3 {t_gpu:.0f} s", flush=True)
                n_req = n_fr = 0; t_gpu = 0.; t_log = time.time()

    threading.Thread(target=worker, daemon=True).start()
    if os.path.exists(a.socket):
        os.unlink(a.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(a.socket); srv.listen(64)
    print(f"[judge] listening on {a.socket}", flush=True)
    while True:
        c, _ = srv.accept(); threading.Thread(target=serve, args=(c,), daemon=True).start()


if __name__ == "__main__":
    main()
