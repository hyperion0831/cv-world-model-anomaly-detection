#!/usr/bin/env python
"""move_pillbottle_pad single-arm episodes (mpcollect.py h5) -> an IWS training cache (2026-11-29).  = lift_pot_20261025/code/convert_lp.py
with the 4-d fixed-wrist action and the pill-bottle kinds; the frame recipe and the zarr layout are unchanged (metadata from MP_TEMPLATE).

  <MP_DST>/{train,val}/cache.zarr.zip   data/head_camera (N,128,128,3) Jpeg2k(50) per frame = stored JPEG -> cv2 INTER_AREA 128 ->
      Jpeg2k(50); data/action (N,4) float32 = act4 per frame [x y z g] of the working (left) arm: achieved link6 position (world, m) +
      commanded gripper (1 open); meta/episode_ends.  manifest.json one row per episode (+ arm, the fixed wrist quaternion, workspace).
  <MP_DST_EVAL>/val/...                 the `eval` episodes (reserved seeds), never in training.
CHANGED vs convert_lp: no frame quotas -- the collection plan already set the kind mix by frames (mpcollect plan, shares x 1.1, stopped
at the global frame target), so every usable episode is kept; 1 % of each label (>= 1) to val.  Truncation as convert_lp (one arm):
keep frames [0, T_keep), T_keep = the first frame with track_mm > 100 or an achieved step > 5 cm; drop if < MIN_T.

    MP_REPO=<iws code root> MP_TEMPLATE=<dataset dir with train/cache.zarr.zip whose .zarray metadata is copied> MP_DST=<dataset dir>
    python convert_mp.py --src <out_dir>[,<out_dir>...] --stage main [--dry]
    python convert_mp.py --src <eval out dir> --stage eval --eval ;  python convert_mp.py --check ;  python convert_mp.py --finalize
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("MP_REPO", str(Path(__file__).resolve().parents[2])))
TEMPLATE = Path(os.environ.get("MP_TEMPLATE", str(REPO / "data/robotwin/ab_ee8_slow_s20260924")))
DST = Path(os.environ.get("MP_DST", str(REPO / "data/robotwin/mp_arm4_s20261129")))
DST_EVAL = Path(os.environ.get("MP_DST_EVAL", str(DST.parent / (DST.name + "_eval"))))
A_DIM = 4
MIN_T = 20
VAL_FRAC = 0.01
STUCK_MM, JUMP_CM = 100.0, 5.0
LABELS = ("plain_success", "perturbed_success", "perturbed_fail", "nearmiss_retry_success", "nearmiss_retry_fail", "nearmiss",
          "misplace_retry_success", "misplace_retry_fail", "place_fail", "grip_openlift", "grip_midclose", "grip_release", "grip_partial",
          "regrasp", "relocate", "explore_push", "explore_toppled", "explore_wander", "explore_align")


def usable(r):
    return not ("error" in r or r.get("n_steps", 0) + 1 < MIN_T or r.get("label") in ("plain_fail", None))


def codec():
    from interactive_world_sim.utils.imagecodecs_numcodecs import Jpeg2k
    return Jpeg2k(level=50)


def frame128(jpg: bytes):
    import cv2
    x = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA))


def t_keep(h5):
    """First fault frame (the arm stuck > STUCK_MM or an achieved step > JUMP_CM) -> keep [0, that frame); T_rec if none."""
    import h5py
    with h5py.File(h5, "r") as h:
        a = np.asarray(h["act4"][:], np.float64); tr = np.asarray(h["track_mm"][:], np.float64).reshape(-1)
    T = len(a)
    stuck = np.where(tr > STUCK_MM)[0]                                 # track_mm[i] belongs to frame i + 1 (observed after the step)
    st = np.linalg.norm(np.diff(a[:, 0:3], axis=0), axis=1) * 100
    jump = np.where(st > JUMP_CM)[0]
    cands = [T]
    if len(stuck):
        cands.append(int(stuck[0]) + 1)
    if len(jump):
        cands.append(int(jump[0]) + 1)
    return T, int(min(cands))


def encode_episode(job):
    import h5py
    h5, T = job
    J = codec()
    with h5py.File(h5, "r") as h:
        a = np.asarray(h["act4"][:T], np.float32)
        fr = [J.encode(frame128(bytes(b))) for b in h["frames_jpg"][:T]]
    assert len(fr) == len(a) and a.shape[1] == A_DIM and np.isfinite(a).all()
    return a, fr


TK_WORKERS = 12


def _tk(h5):
    try:
        return h5, list(t_keep(h5)), None
    except Exception as e:  # noqa: BLE001
        return h5, None, repr(e)[:120]


def tkeep_many(d, paths):
    """t_keep of many h5 in parallel, memoised in <src dir>/tkeep_cache.json (key = path:size:mtime_ns)."""
    cf = Path(d) / "tkeep_cache.json"
    cache = json.load(open(cf)) if cf.exists() else {}
    keys = {}
    for p in paths:
        st = os.stat(p)
        keys[p] = f"{p}:{st.st_size}:{st.st_mtime_ns}"
    todo = [p for p in paths if keys[p] not in cache]
    if todo:
        print(f"  t_keep: {len(todo)} of {len(paths)} h5 not in {cf.name}, {TK_WORKERS} processes", flush=True)
        with Pool(TK_WORKERS) as pool:
            for h5, tk, err in pool.imap_unordered(_tk, todo, chunksize=8):
                cache[keys[h5]] = tk if err is None else {"error": err}
        json.dump(cache, open(cf, "w"))
    return {p: cache[keys[p]] for p in paths}


def rows_of(src_dirs, stage, need_all=False):
    """One row per key (the last usable record of a key; keys are unique across hosts: prefixes l / a / b).  An h5 that is missing
    is dropped -- or, with need_all, is an error (the final build must see every recorded episode)."""
    rows, bad, missing, seen = [], [], [], set()
    for d in src_dirs:
        d = Path(d)
        lines = []
        for st in stage.split(","):
            f = d / f"episodes_{st}.jsonl"
            if f.exists():
                lines += open(f).read().splitlines()
        last = {}
        for line in lines:
            if not line.strip():
                continue
            r = json.loads(line)
            if usable(r) and r["key"] not in seen:
                last[r["key"]] = r
        seen |= set(last)
        for key, r in last.items():
            r["h5"] = str(d / "episodes" / f"{key}.h5")
        present = {key: r for key, r in last.items() if os.path.exists(r["h5"])}
        missing += [k for k in last if k not in present]
        tks = tkeep_many(d, [r["h5"] for r in present.values()])
        for key, r in present.items():
            tk = tks[r["h5"]]
            if isinstance(tk, dict):
                bad.append((key, tk["error"]))
                continue
            T_rec, T = tk
            r["T_rec"], r["T"] = int(T_rec), int(T)
            if r["T"] < MIN_T:
                continue
            rows.append(r)
    if bad:
        print(f"  dropped {len(bad)} unreadable h5: {bad[:5]}", flush=True)
    if missing:
        print(f"  {len(missing)} recorded episodes have no h5: {missing[:5]}", flush=True)
        assert not need_all, f"{len(missing)} h5 missing -- the transfer is not complete"
    rows.sort(key=lambda r: r["key"])
    return rows


def select(src_dirs, stage, need_all=False):
    rows = [r for r in rows_of(src_dirs, stage, need_all) if r["kind"] != "eval"]
    unk = Counter(r["label"] for r in rows if r["label"] not in LABELS)
    assert not unk, f"labels not in LABELS: {dict(unk)}"
    rng = np.random.default_rng(20261129)
    vk = set()
    for lab, n in Counter(r["label"] for r in rows).items():
        ks = [r["key"] for r in rows if r["label"] == lab]
        vk.update(rng.choice(ks, min(max(1, int(round(VAL_FRAC * len(ks)))), len(ks)), replace=False).tolist())
    val = [r for r in rows if r["key"] in vk]
    train = [r for r in rows if r["key"] not in vk]
    per = {lab: dict(episodes=sum(r["label"] == lab for r in train), frames=sum(r["T"] for r in train if r["label"] == lab),
                     val=sum(r["label"] == lab for r in val)) for lab in LABELS}
    return train, val, per


def write_split(rows, dst, split, pool):
    tz = zipfile.ZipFile(TEMPLATE / "train" / "cache.zarr.zip")
    meta = {n: json.loads(tz.read(n)) for n in ("data/head_camera/.zarray", "data/action/.zarray", "meta/episode_ends/.zarray")}
    other = [i for i in tz.infolist() if i.filename.split("/")[-1] in (".zgroup", ".zattrs")]
    (dst / split).mkdir(parents=True, exist_ok=True)
    tmp = dst / split / "cache.zarr.zip.part"
    z = zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED)
    for i in other:
        z.writestr(i, tz.read(i.filename))
    n, acts, ends = 0, [], []
    for k, (a, fr) in enumerate(pool.imap(encode_episode, [(r["h5"], r["T"]) for r in rows], chunksize=2)):
        for t, b in enumerate(fr):
            z.writestr(f"data/head_camera/{n + t}.0.0.0", b)
        acts.append(a); n += len(a); ends.append(n)
        if (k + 1) % 200 == 0:
            print(f"  {dst.name}/{split}: {k + 1}/{len(rows)} episodes, {n} frames", flush=True)
    A = np.concatenate(acts).astype(meta["data/action/.zarray"]["dtype"])
    E = np.asarray(ends, dtype=meta["meta/episode_ends/.zarray"]["dtype"])
    mc, ma, me = meta["data/head_camera/.zarray"], meta["data/action/.zarray"], meta["meta/episode_ends/.zarray"]
    mc["shape"][0] = n
    ma["shape"] = [n, A_DIM]; ma["chunks"] = [n, A_DIM]                 # CHANGED: the template is an 8-d dataset
    me["shape"][0] = len(E); me["chunks"][0] = len(E)
    z.writestr("data/head_camera/.zarray", json.dumps(mc)); z.writestr("data/action/.zarray", json.dumps(ma))
    z.writestr("data/action/0.0", A.tobytes(order="C"))
    z.writestr("meta/episode_ends/.zarray", json.dumps(me)); z.writestr("meta/episode_ends/0", E.tobytes(order="C"))
    z.close(); tz.close()
    tmp.replace(dst / split / "cache.zarr.zip")
    return n


def ep_rows(rows, split):
    return [dict(split=split, key=r["key"], kind=r["label"], T=r["T"], T_rec=r["T_rec"], host=r.get("host"), seed=r.get("seed"), pose=r.get("pose"),
                 mode=r.get("mode"), h5=r["h5"], step_cm=r.get("step_cm"), success_end=r.get("success_end"), bottle_up_end=r.get("bottle_up_end"),
                 bottle_z_max_cm=r.get("bottle_z_max_cm"), start=r.get("start")) for r in rows]


def h5_attrs(rows):
    import h5py
    with h5py.File(rows[0]["h5"], "r") as h:
        return dict(arm=str(h.attrs["arm"]), quat=json.loads(h.attrs["quat"]), workspace=json.loads(h.attrs["ws"]), action_layout=str(h.attrs["action_layout"]))


def build(src_dirs, stage, workers):
    train, val, per = select(src_dirs, stage, need_all=True)
    print("per label:", json.dumps(per))
    DST.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        n_tr = write_split(train, DST, "train", pool)
        n_va = write_split(val, DST, "val", pool)
    eps = ep_rows(train, "train") + ep_rows(val, "val")
    man = dict(dataset=DST.name, task="move_pillbottle_pad", bottle_models=sorted({int(r["pose"][0]) for r in train}), action_mode="arm4_fixed_wrist",
               output_hz=10, action_semantics="act4 = [x y z g] of the working arm: achieved link6 position (world, m) + commanded gripper (1 open); "
               "wrist orientation fixed (quat), the other arm parked open", **h5_attrs(train),
               kinds=dict(Counter(e["kind"] for e in eps if e["split"] == "train")), frames=dict(train=n_tr, val=n_va), per_label=per,
               hosts=dict(Counter(str(e["host"]) for e in eps)),
               truncation=dict(rule=f"keep frames before the first frame with track_mm > {STUCK_MM} mm or an achieved step > {JUMP_CM} cm; drop if < {MIN_T}"),
               collector="outputs/move_pillbottle_pad_20261129/code/mpcollect.py", episodes=eps)
    json.dump(man, open(DST / "manifest.json", "w"))
    print(f"wrote {DST}: train {n_tr} frames / {len(train)} eps, val {n_va} frames / {len(val)} eps")


def build_eval(src_dirs, stage, workers):
    ev = [r for r in rows_of(src_dirs, stage, need_all=True) if r["kind"] == "eval"]
    DST_EVAL.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        n = write_split(ev, DST_EVAL, "val", pool)
    json.dump(dict(dataset=DST_EVAL.name, reserved_scenes=True, frames=dict(val=n), episodes=ep_rows(ev, "val")), open(DST_EVAL / "manifest.json", "w"))
    print(f"wrote {DST_EVAL}: val {n} frames / {len(ev)} eps")


def check():
    import h5py
    import zarr
    from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
    register_codecs()
    man = json.load(open(DST / "manifest.json"))
    res = {}
    J = codec(); rng = np.random.default_rng(0)
    for split in ("train", "val"):
        b = zarr.open(zarr.ZipStore(str(DST / split / "cache.zarr.zip"), mode="r"), mode="r")
        E = b["meta/episode_ends"][:]; A = b["data/action"][:]
        rows = [e for e in man["episodes"] if e["split"] == split]
        res[f"{split}_frames"] = int(E[-1]); res[f"{split}_episodes"] = len(E)
        res[f"{split}_action_dim_4"] = bool(A.ndim == 2 and A.shape[1] == A_DIM)
        res[f"{split}_manifest_matches_cache"] = bool(len(rows) == len(E) and all(int(r["T"]) == int(t) for r, t in zip(rows, np.diff(np.r_[0, E]))))
        res[f"{split}_frames_eq_actions"] = bool(b["data/head_camera"].shape[0] == len(A) == int(E[-1]))
        res[f"{split}_actions_finite"] = bool(np.isfinite(A).all())
        res[f"{split}_gripper_in_01"] = bool((A[:, 3] >= -1e-6).all() and (A[:, 3] <= 1 + 1e-6).all())
        ok_a = ok_f = ok_t = True
        for i in rng.choice(len(rows), min(6, len(rows)), replace=False):
            r = rows[int(i)]; s = 0 if i == 0 else int(E[i - 1]); T = int(r["T"])
            with h5py.File(r["h5"], "r") as h:
                ok_a &= np.array_equal(A[s:s + T], np.asarray(h["act4"][:T], np.float32))
                for t in (0, T // 2, T - 1):
                    ok_f &= np.array_equal(b["data/head_camera"][s + t], J.decode(J.encode(frame128(bytes(h["frames_jpg"][t])))))
            ok_t &= t_keep(r["h5"])[1] >= T
        res[f"{split}_actions_match_h5"] = bool(ok_a); res[f"{split}_frames_match_recipe"] = bool(ok_f); res[f"{split}_no_fault_frames"] = bool(ok_t)
        if split == "train":
            st = np.linalg.norm(np.diff(A[:, 0:3], axis=0), axis=1) * 100
            keep = np.ones(len(st), bool); keep[E[:-1] - 1] = False
            st = st[keep]; mv = st[st >= 0.05]
            res["train_step_cm"] = dict(moving_p50=round(float(np.median(mv)), 3), moving_p90=round(float(np.percentile(mv, 90)), 3),
                                        moving_p99=round(float(np.percentile(mv, 99)), 3), still_frac=round(float((st < 0.05).mean()), 3),
                                        max=round(float(st.max()), 2))
            res["train_action_min"] = A.min(0).round(5).tolist(); res["train_action_max"] = A.max(0).round(5).tolist()
    print(json.dumps(res, indent=1))
    json.dump(res, open(DST / "check.json", "w"), indent=1)
    bad = [k for k, v in res.items() if isinstance(v, bool) and not v]
    assert not bad, f"failed: {bad}"


def finalize():
    """MD5SUMS + a 5-episode gate hdf5 of the val split (ae_gate.py layout), as convert_lp.finalize."""
    import hashlib
    import h5py
    import zarr
    from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
    register_codecs()
    b = zarr.open(zarr.ZipStore(str(DST / "val/cache.zarr.zip"), mode="r"), mode="r")
    E = b["meta/episode_ends"][:]
    G = DST.parent / (DST.name + "_gatehdf5") / "val"
    G.mkdir(parents=True, exist_ok=True)
    for i in range(min(5, len(E))):
        s = 0 if i == 0 else int(E[i - 1]); e = int(E[i])
        with h5py.File(G / f"episode_{i}.hdf5", "w") as h:
            h.create_dataset("obs/images/head_camera", data=np.stack([b["data/head_camera"][t] for t in range(s, e)]))
            h.create_dataset("action", data=b["data/action"][s:e])
    lines = []
    for f in ("train/cache.zarr.zip", "val/cache.zarr.zip", "manifest.json"):
        m = hashlib.md5()
        with open(DST / f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                m.update(chunk)
        lines.append(f"{m.hexdigest()}  {f}")
    open(DST / "MD5SUMS", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("gate hdf5 ->", G)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=""); ap.add_argument("--stage", default="main"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--partial", action="store_true", help="build from the h5 present (a probe dataset for timing), not the final one")
    a = ap.parse_args()
    TK_WORKERS = a.workers
    sys.path.insert(0, str(REPO))
    if a.check:
        check()
    elif a.finalize:
        finalize()
    elif a.dry:
        tr, va, per = select(a.src.split(","), a.stage)
        print(json.dumps(dict(per_label=per, n_train=len(tr), n_val=len(va), train_frames=sum(r["T"] for r in tr), val_frames=sum(r["T"] for r in va)), indent=1))
    elif a.eval:
        build_eval(a.src.split(","), a.stage, a.workers)
    elif a.partial:
        train, val, per = select(a.src.split(","), a.stage, need_all=False)
        DST.mkdir(parents=True, exist_ok=True)
        with Pool(a.workers) as pool:
            n_tr = write_split(train, DST, "train", pool); n_va = write_split(val, DST, "val", pool)
        json.dump(dict(dataset=DST.name, probe=True, frames=dict(train=n_tr, val=n_va)), open(DST / "manifest.json", "w"))
        print(f"probe dataset {DST}: train {n_tr} / val {n_va} frames")
    else:
        build(a.src.split(","), a.stage, a.workers)
