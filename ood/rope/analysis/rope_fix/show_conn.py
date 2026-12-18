"""show_conn.py: a picture of the connectivity signal on given (source, episode, frame) triples: rope pieces coloured by joined group,
arm (red tint) and clip (yellow tint) masks, conn value. -> fig/<out>.png"""
import sys, json
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN
OR = CN.OR; O = CN.O
def frames(name, ep):
    m = np.load(OR / f"res/masks/{name}.npz")
    if name.startswith("real"):
        import zarr; from imagecodecs.numcodecs import register_codecs; register_codecs()
        g = zarr.open(f"/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws/{name.split('_')[1]}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; a = np.r_[0, e][ep]; return g["data"]["camera_0_color"][a:e[ep]]
    return np.load(str(m["src"]))["frames"][ep]
def tile(name, ep, t):
    m = np.load(OR / f"res/masks/{name}.npz"); a = np.load(O / f"res/arm/{name}.npz"); L = m["ep_len"]; i = int(np.r_[0, np.cumsum(L)][ep] + t)
    R = np.unpackbits(m["rope"][i], -1).astype(bool); C = np.unpackbits(m["clip"][i], -1).astype(bool); A = np.unpackbits(a["arm"][i], -1).astype(bool)
    f = frames(name, ep)[t].astype(np.float32); im = f.copy()
    im[A] = .55 * im[A] + .45 * np.array([255, 0, 0]); im[C] = .5 * im[C] + .5 * np.array([255, 220, 0])
    lab, n = ndi.label(R, CN.K8); br = R | ndi.binary_dilation(A | C, iterations=CN.D); bl, _ = ndi.label(br, CN.K8)
    cols = [(0, 255, 0), (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 128, 255)]; gid = {}
    for k in range(1, n + 1):
        g = int(np.bincount(bl[lab == k]).argmax()); gid.setdefault(g, len(gid)); im[lab == k] = cols[gid[g] % 5]
    im = cv2.resize(np.concatenate([f, im], 1).astype(np.uint8), (512, 256), interpolation=cv2.INTER_NEAREST)
    cv2.putText(im, f"{name[:22]} e{ep} t{t} conn {CN.conn_frame(R, A, C):.2f}", (4, 14), 0, .42, (255, 255, 255), 1); return im
if __name__ == "__main__":
    out = sys.argv[1]; trip = [a.split(":") for a in sys.argv[2:]]
    T = [tile(n, int(e), int(t)) for n, e, t in trip]
    while len(T) % 2: T.append(np.zeros_like(T[0]))
    img = np.concatenate([np.concatenate(T[i:i + 2], 1) for i in range(0, len(T), 2)], 0); cv2.imwrite(str(O / f"fig/{out}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
