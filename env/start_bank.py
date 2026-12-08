"""Recorded start states for the world-model env: a manifest plus one latent/action window per draw.

WHY
  The MuJoCo-domain envs randomise a start by re-rendering the T in MuJoCo (env/mj_warmup.py).
  The REAL-domain world model has no simulator behind it, so a start has to be a RECORDED
  state: ten real camera frames (+ their achieved-EE history) as the warmup, followed by the
  dreamed steps that brought the grippers to HOME. Those windows are exactly what the WM
  wrapper keeps as its reset state (``_z0_hist`` / ``_a0_hist``), so a reset is an index lookup.

  The windows are produced outside (for the up11 banks of the real model outputs/pusht_real:
  outputs/diagnostics/medium_center_20261029/code/build_up11.py; CHANGED 2026-11-12: the camera-1
  model's th140 draws are deleted with it); `build` only copies them. The other two bakers build windows:
  `from-reset-set` (MuJoCo sim draws) and `from-robotwin-selection` (RoboTwin cache episodes).

  CHANGED (ADDED 2026-09-16, user "走 start_bank"): ``from-reset-set`` also bakes a MuJoCo-domain
  reset SET into a bank. env/mj_warmup.MJWarmupSampler.sample_from_draw is deterministic, so the
  N draws of a set render the SAME N windows on every episode -- the reset_set path re-renders
  them every time. Baking them once removes MuJoCo (and dm_control / gym_aloha / sapien) from the
  TRAINING host entirely, which is what lets the sim finetune run where none of that is installed.

LAYOUT  (one directory)
    manifest.json   {"kind": "wm_start_bank", "n": 30, "goal": <goal .pt>, "home_m": [4],
                     "wm_ckpt_sha256": <the checkpoint the windows were encoded with>,
                     "source": <where they came from>, "draws": [ {draw, window, episode, t,
                     K_move, T_start [cx, cy, theta_deg], ...}, ... ]}
    drawNN.pt       {"z_hist": (W, C, h, w) float32, "a_hist": (W, A) float32 NORMALISED with
                     the same checkpoint's action affine (colocated: a_hist[i] produced z_hist[i])}

USAGE  (CHANGED 2026-11-12: the real examples are the ours_medium_up11 bank of outputs/pusht_real)
    python -m env.start_bank from-demos --runs data/wm_demos/ours_medium_up11 \
        --out <bank dir>                                            # the demos' own starts (BC eval / RL)
    python -m env.start_bank build --src <dir with starts_<set>.json + <set>_drawNN_window.pt> --set <set> \
        --out <bank dir> --goal repro_assets/goals/ours_medium_up11_goal.pt \
        --wm_ckpt outputs/pusht_real/checkpoints/pusht_real.ckpt
        # = how repro_assets/reset_sets/ours_medium_up11_bank was made (build_up11.py above; copied to
        #   repro_assets with its goal path rewritten)
    python -m env.start_bank from-reset-set --reset_set repro_assets/reset_sets/centre_task1_bc50.json \
        --out repro_assets/reset_sets/centre_task1_bc50_bank        # sim draws, baked (no MuJoCo at train time)
    python -m env.start_bank from-robotwin-selection --selection data/dice/robotwin_teleop25_nm164k/selection.json \
        --out repro_assets/reset_sets/robotwin_teleop25_bank   # RoboTwin: 9 real frames + raw poses + pos_rest per draw
    bank = StartBank.load("repro_assets/reset_sets/ours_medium_up11_bank/manifest.json", device="cuda:0")
    z_hist, a_hist, meta = bank[i]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
KIND = "wm_start_bank"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class StartBank:
    draws: list[dict]
    z: torch.Tensor                 # (N, W, C, h, w)
    a: torch.Tensor                 # (N, W, A)  NORMALISED (the checkpoint's action affine)
    goal: str = ""
    home_m: list = field(default_factory=list)
    wm_ckpt_sha256: str = ""
    source: str = ""
    path: str = ""
    # CHANGED (ADDED 2026-09-27): a RoboTwin bank also carries the RAW (metric) action history, kept on the
    # CPU in float64 -- the env's quaternion sign continuity starts from the last raw pose -- and names its
    # domain; None / "" for the PushT banks written before.
    a_raw: torch.Tensor | None = None       # (N, W, A) float64, CPU
    domain: str = ""

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        i = int(i) % len(self.draws)
        return self.z[i], self.a[i], self.draws[i]

    @classmethod
    def load(cls, manifest: str | Path, device: str = "cpu") -> "StartBank":
        p = Path(manifest)
        if not p.is_absolute():
            p = REPO_ROOT / p
        d = json.loads(p.read_text())
        if d.get("kind") != KIND:
            raise ValueError(f"{p} is not a {KIND} file (kind={d.get('kind')!r})")
        draws = list(d["draws"])
        if not draws:
            raise ValueError(f"{p} has no draws")
        zs, as_, raws = [], [], []
        for x in draws:
            w = torch.load(p.parent / x["window"], map_location="cpu", weights_only=False)
            zs.append(w["z_hist"].float())
            as_.append(w["a_hist"].float())
            raws.append(w.get("a_raw", None))
        z = torch.stack(zs).to(device)
        a = torch.stack(as_).to(device)
        if z.dim() != 5 or a.dim() != 3 or z.shape[:2] != a.shape[:2]:
            raise ValueError(f"{p}: windows must be (W,C,h,w)/(W,A); got {tuple(z.shape)} / {tuple(a.shape)}")
        a_raw = None
        if all(r is not None for r in raws):
            a_raw = torch.stack([r.double() for r in raws])
            if a_raw.shape != a.shape:
                raise ValueError(f"{p}: a_raw {tuple(a_raw.shape)} != a_hist {tuple(a.shape)}")
        return cls(draws=draws, z=z, a=a, goal=d.get("goal", ""), home_m=list(d.get("home_m", [])),
                   wm_ckpt_sha256=d.get("wm_ckpt_sha256", ""), source=d.get("source", ""), path=str(p),
                   a_raw=a_raw, domain=str(d.get("domain", "")))


def build(src: str | Path, set_name: str, out: str | Path, goal: str, wm_ckpt: str | None) -> Path:
    """Copy ``<src>/<set>_drawNN_window.pt`` + the draw metadata of ``<src>/starts_<set>.json``
    into ``out/`` and write ``out/manifest.json``. Read-only on ``src``."""
    src, out = Path(src), Path(out)
    if not src.is_absolute():
        src = REPO_ROOT / src
    if not out.is_absolute():
        out = REPO_ROOT / out
    starts = json.loads((src / f"starts_{set_name}.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    draws = []
    for d in starts["draws"]:
        i = int(d["draw"])
        name = f"draw{i:02d}.pt"
        shutil.copyfile(src / f"{set_name}_draw{i:02d}_window.pt", out / name)
        draws.append({"draw": i, "window": name, "episode": int(d["episode"]), "hdf5": d["hdf5"],
                      "t": int(d["t"]), "K_move": int(d["K_move"]), "hold": int(d["hold"]),
                      "T_start": [float(v) for v in d["T_after"]],
                      "T_real_frame": [float(v) for v in d["T_real"]],
                      "drift_px": float(d["dpos_px"]), "drift_deg": float(d["dtheta_deg"])})
    manifest = {"kind": KIND, "n": len(draws), "goal": goal, "home_m": list(starts["home_m"]),
                "theta0": float(starts["theta0"]), "box": list(starts["box"]), "ang_tol": float(starts["ang_tol"]),
                "wm_ckpt_sha256": _sha256(Path(wm_ckpt)) if wm_ckpt else "",
                "source": f"{src.name}/starts_{set_name}.json", "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


def _find_window(bank_manifest: Path, episode: int, t: int, window_name: str) -> Path:
    """The window file built from real frame (episode, t): the named bank's entry if it still
    matches, else the same (episode, t) in any outputs/diagnostics/real_starts_*/ set."""
    d = json.loads(bank_manifest.read_text()) if bank_manifest.exists() else {"draws": []}
    for x in d["draws"]:
        if int(x["episode"]) == episode and int(x["t"]) == t:
            return bank_manifest.parent / x["window"]
    for sj in sorted((REPO_ROOT / "outputs/diagnostics").glob("real_starts_*/starts_*.json")):
        for x in json.loads(sj.read_text())["draws"]:
            if int(x["episode"]) == episode and int(x["t"]) == t:
                w = sj.parent / f"{sj.stem[len('starts_'):]}_draw{int(x['draw']):02d}_window.pt"
                if w.exists():
                    return w
    raise FileNotFoundError(f"no start window for real frame (episode {episode}, t {t}); "
                            f"bank {bank_manifest} was rebuilt and no diagnostics set has it")


def from_demos(runs: str | Path, out: str | Path) -> Path:
    """CHANGED (ADDED 2026-09-14, user): the bank of exactly the starts the recorded demos used --
    one entry per saved episode, in episode order (repeats kept), windows copied from the bank
    each episode's summary names. This is what BC evaluation and RL resets are restricted to,
    the real-domain counterpart of ``env.reset_sets from-demos``."""
    runs, out = Path(runs), Path(out)
    if not runs.is_absolute():
        runs = REPO_ROOT / runs
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    draws, src_manifests = [], set()
    for s in sorted(runs.glob("ep*.summary.json"), key=lambda p: int(p.stem[2:5])):
        j = json.loads(s.read_text())
        if not j.get("done") or "start_bank_draw" not in j:
            continue
        d = dict(j["start_bank_draw"])
        src = Path(j["start_bank"])
        if not src.is_absolute():
            src = REPO_ROOT / src
        src_manifests.add(str(src))
        # the window is identified by the REAL frame it was built from (episode, t), never by
        # its index: a bank can be rebuilt with a different draw set under the same path
        window = _find_window(src, int(d["episode"]), int(d["t"]), d["window"])
        name = f"{s.stem[:5]}_draw{int(d['draw']):02d}.pt"
        shutil.copyfile(window, out / name)
        d.update(window=name, source_episode=s.stem[:5], source_bank=j["start_bank"], source_window=str(window))
        draws.append(d)
    if not draws:
        raise ValueError(f"no saved start-bank episodes under {runs}")
    ref = json.loads(Path(sorted(src_manifests)[0]).read_text())
    manifest = {"kind": KIND, "n": len(draws), "goal": ref.get("goal", ""), "home_m": ref.get("home_m", []),
                "wm_ckpt_sha256": ref.get("wm_ckpt_sha256", ""),
                "source": f"from-demos:{runs.name} ({len(draws)} episodes, {len({d['draw'] for d in draws})} distinct draws) <- {sorted(src_manifests)}",
                "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


def from_reset_set(reset_set: str | Path, out: str | Path, wm_ckpt: str | None = None,
                   device: str = "cuda:0", image_size: int = 128, frame_stride: int = 5,
                   normalizer: str | None = None,
                   pose_calib: str = "repro_assets/mujoco_pose_calib.json") -> Path:
    """CHANGED (ADDED 2026-09-16, user): bake a MuJoCo reset SET (env/reset_sets.py) into a bank.

    ``MJWarmupSampler.sample_from_draw`` carries the draw's exact (dx, dy, dtheta) and its
    settle+hold render uses no RNG, so a set's N draws are N FIXED warmup windows that the
    reset_set path re-renders on every episode. Baking them once is behaviour-preserving and
    takes MuJoCo out of the training host.

    CHANGED (2026-09-28): the wrapper's live-reset path this used to drive (``_reset_from_draw`` ->
    ``_set_warmup``) was deleted with the other live resets on 2026-09-27, which left this command broken
    (manual red flag Y36). Its body is now here, verbatim in effect: render the draw with
    env/mj_warmup.MJWarmupSampler.sample_from_draw (the collector-exact perturbation), encode the frames
    with the checkpoint through env/wm_core (the same encode the wrapper used), normalise the achieved
    poses with the checkpoint's action affine, and convert the settled T pose to pixels with the MuJoCo
    calibration. Re-baking centre_task1_bc50.json on 2026-09-28 reproduced the existing bank bit for bit.

    A bank has ONE fixed goal (the wrapper's bank branch sets ``goal = base_goal``), so a set
    with goal noise is refused rather than silently flattened.
    """
    import numpy as np
    from env.mj_warmup import MJWarmupSampler
    from env.pusht_assets import ActionNormalizer, PoseCalibration
    from env.reset_sets import validate_draw
    from env.wm_core import WMSpec, WorldModelCore
    from rl.dice.wm_wrapper import DEFAULTS, WARMUP_LEN

    rs_path = Path(reset_set)
    if not rs_path.is_absolute():
        rs_path = REPO_ROOT / rs_path
    out = Path(out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    spec = json.loads(rs_path.read_text())
    noisy = [i for i, d in enumerate(spec["draws"])
             if any(float(v) != 0.0 for v in d["goal_dpx"]) or float(d["goal_dth_deg"]) != 0.0]
    if noisy:
        raise ValueError(f"{rs_path} puts goal noise on {len(noisy)} of {len(spec['draws'])} draws "
                         f"(first {noisy[:5]}); a start bank has one fixed goal and cannot carry them")
    ck = wm_ckpt or DEFAULTS["wm_ckpt"]
    ck_path = Path(ck)
    if not ck_path.is_absolute():
        ck_path = REPO_ROOT / ck_path
    norm = ActionNormalizer.load(REPO_ROOT / (normalizer if normalizer is not None else DEFAULTS["normalizer"]))
    calib = PoseCalibration.load(REPO_ROOT / pose_calib)
    core = WorldModelCore.get(WMSpec.pusht(ck_path), device)
    assert core.resolution == int(image_size), (core.resolution, image_size)
    hdf5 = Path(spec["initial_hdf5"])
    if not hdf5.is_absolute():
        hdf5 = REPO_ROOT / hdf5
    sampler = MJWarmupSampler(str(hdf5), int(spec["initial_frame"]), stride=int(frame_stride), window=WARMUP_LEN, seed=0)

    out.mkdir(parents=True, exist_ok=True)
    draws = []
    for i, d in enumerate(spec["draws"]):
        d = validate_draw(d)
        frames, acts_m, t_pose = sampler.sample_from_draw(d, calib)          # (W,128,128,3) u8, (W,4) m, (x, y, yaw)
        rgb = torch.from_numpy(frames).permute(0, 3, 1, 2).float().to(device) / 255.0
        z = core.encode_chw(rgb).detach().cpu().float()
        a = torch.from_numpy(norm.normalize(acts_m)).float()
        x, y, yaw = t_pose
        cx, cy, th = calib.to_pixels(np.array([x]), np.array([y]), np.array([yaw]))
        name = f"draw{i:02d}.pt"
        torch.save({"z_hist": z, "a_hist": a}, out / name)
        draws.append({"draw": i, "window": name,
                      "T_start": [float(cx[0]), float(cy[0]), float(th[0])],
                      "start_dpx": [float(v) for v in d["start_dpx"]],
                      "start_dth_deg": float(d["start_dth_deg"])})

    manifest = {"kind": KIND, "n": len(draws), "goal": spec["base_goal"], "home_m": [],
                "wm_ckpt_sha256": _sha256(ck_path),
                "source": f"from-reset-set:{rs_path.name} ({len(draws)} draws, "
                          f"{spec['initial_hdf5']}#{spec['initial_frame']}, stride {frame_stride})",
                "reset_set": str(rs_path), "initial_hdf5": spec["initial_hdf5"],
                "initial_frame": int(spec["initial_frame"]), "noise": spec.get("noise", {}),
                "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


def from_robotwin_selection(selection: str | Path | None, out: str | Path, wm_ckpt: str | None = None,
                            run_cfg: str | None = None, data_dir: str | None = None, estimator: str | None = None,
                            device: str = "cuda:0", split: str | None = None, kind: str | None = None) -> Path:
    """CHANGED (ADDED 2026-09-27): bake a RoboTwin adjust_bottle start bank from a selection.json
    (rl/dice/convert_robotwin.py) -- or, without one, from every `kind` episode of `split`.

    One draw per selected cache episode: the latents of its 9 REAL first frames (frames 0..8, encoded
    with the checkpoint -- exactly what rl/dice/robotwin_wm_wrapper.py's reset encoded on the fly until
    2026-09-27), their achieved poses NORMALISED with the checkpoint's action affine (a_hist) and RAW
    (a_raw, the quaternion sign continuity's starting point), and the bottle-pose estimator's median
    reading over those frames (pos_rest, the reward's reference for the bottle at rest).
    """
    import numpy as np
    from env.wm_core import WMSpec, WorldModelCore
    from rl.dice.convert_robotwin import DEFAULT_DATA, open_cache
    from rl.dice.robotwin_estimator import BottleEstimator
    from rl.dice.robotwin_wm_wrapper import DEFAULTS, OBS_KEY, WARMUP_LEN

    def _abs(p):
        p = Path(p)
        return p if p.is_absolute() else REPO_ROOT / p

    out = _abs(out)
    ck, rc, dd = _abs(wm_ckpt or DEFAULTS["wm_ckpt"]), _abs(run_cfg or DEFAULTS["run_cfg"]), _abs(data_dir or DEFAULT_DATA)
    if selection:
        sel = json.loads(_abs(selection).read_text())
        split = str(sel["split"]) if split is None else str(split)
        assert sel["split"] == split, (sel["split"], split)
        episodes = [int(r["cache_ep"]) for r in sel["episodes"]]
        src = f"from-robotwin-selection:{_abs(selection)}"
    else:
        split = split or "train"
        kind = kind or "plain_success"
        episodes = None
        src = f"from-robotwin-kind:{kind}@{split}"
    z, starts, ends, eps = open_cache(dd, split)
    if episodes is None:
        episodes = [i for i, e in enumerate(eps) if e["kind"] == kind]
    assert len(episodes) > 0
    core = WorldModelCore.get(WMSpec.robotwin(ck, rc, deterministic=True), device)
    est = BottleEstimator(estimator, device)
    out.mkdir(parents=True, exist_ok=True)
    draws = []
    for k, ep in enumerate(episodes):
        s, e = int(starts[ep]), int(ends[ep])
        assert e - s >= WARMUP_LEN + 1, (ep, e - s)
        frames = z["data/" + OBS_KEY][s:s + WARMUP_LEN]                     # (9,H,W,3) uint8, REAL
        acts = z["data/action"][s:s + WARMUP_LEN].astype(np.float64)        # (9,8) raw achieved poses
        zh = core.encode(frames).detach().cpu().float()
        ah = torch.from_numpy(acts * core.a_scale + core.a_offset).float()
        pos_rest = est.rest_reading(frames)
        name = f"draw{k:02d}.pt"
        torch.save({"z_hist": zh, "a_hist": ah, "a_raw": torch.from_numpy(acts)}, out / name)
        draws.append({"draw": k, "window": name, "cache_ep": int(ep), "src": eps[ep].get("src", ""),
                      "kind": eps[ep].get("kind", ""), "T": int(e - s),
                      "pos_rest": [float(v) for v in pos_rest]})
    manifest = {"kind": KIND, "domain": "robotwin", "n": len(draws), "goal": "", "home_m": [],
                "wm_ckpt_sha256": _sha256(ck), "wm_ckpt": str(ck), "run_cfg": str(rc), "data_dir": str(dd),
                "split": split, "selection": str(_abs(selection)) if selection else "",
                "estimator": est.path, "estimator_sha256": _sha256(Path(est.path)), "warmup_len": WARMUP_LEN,
                "source": src, "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


# CHANGED (ADDED 2026-11-26; user: "那我们用2500 ckpt结合robometer reward训吧" -> "我希望在本地跑"): the two-arm (bim8) RoboTwin bank
def from_bim8_starts(starts: str | Path, data_dir: str | Path, out: str | Path, wm_ckpt: str | Path, run_cfg: str | Path,
                     sets: str = "train", split: str = "train", device: str = "cuda:0") -> Path:
    """Bake a bim8 bank (rl/dice/robotwin_bim8_wm_wrapper.py) from a physics starts file (the simulator line's
    sim/robotwin/starts/<task>.json layout: {"task", "starts": [{"index": cache episode of `split`, "set": train | eval, ...}]}):
    one draw per start whose set is in `sets` (comma list), in the file's order -- the latents of the cache episode's 9 REAL first
    frames (encoded with the checkpoint), their achieved poses NORMALISED with the checkpoint's action affine (a_hist) and RAW
    (a_raw), and start_id = the start's position in the file (the physics start the arm model's scene and the physics evaluation
    use). The same windows the lp BC's IWS evaluation warmed the model with (outputs/diagnostics/lp_iws_bc_20261126/code/eval_iws_lp.py)."""
    import numpy as np
    from collect.teleop_ee8_wm import SplitCache
    from env.wm_core import WMSpec, WorldModelCore
    from rl.dice.robotwin_bim8_wm_wrapper import WARMUP_LEN

    def _abs(p):
        p = Path(p)
        return p if p.is_absolute() else REPO_ROOT / p

    out, ck, rc, dd, sp = _abs(out), _abs(wm_ckpt), _abs(run_cfg), _abs(data_dir), _abs(starts)
    sj = json.loads(sp.read_text())
    want = [s for s in str(sets).split(",") if s]
    rows = [(sid, s) for sid, s in enumerate(sj["starts"]) if s["set"] in want]
    assert rows, (sp, want)
    core = WorldModelCore.get(WMSpec.robotwin(ck, rc, deterministic=True), device)
    assert core.n_tokens - 1 == WARMUP_LEN and core.action_dim == 8, (core.n_tokens, core.action_dim)
    cache = SplitCache(dd, split)
    out.mkdir(parents=True, exist_ok=True)
    draws = []
    for k, (sid, s) in enumerate(rows):
        fr, act, _ = cache.read(int(s["index"]))
        assert len(fr) >= WARMUP_LEN + 1, (sid, len(fr))
        frames = np.ascontiguousarray(fr[:WARMUP_LEN])                       # (9,H,W,3) uint8, REAL
        acts = np.asarray(act[:WARMUP_LEN], np.float64)                       # (9,8) raw achieved poses
        zh = core.encode(frames).detach().cpu().float()
        ah = torch.from_numpy(acts * core.a_scale + core.a_offset).float()
        name = f"draw{k:02d}.pt"
        torch.save({"z_hist": zh, "a_hist": ah, "a_raw": torch.from_numpy(acts)}, out / name)
        draws.append({"draw": k, "window": name, "start_id": int(sid), "set": str(s["set"]), "cache_index": int(s["index"]),
                      "T": int(len(fr))})
    manifest = {"kind": KIND, "domain": "robotwin_bim8", "task": str(sj.get("task", "")), "n": len(draws), "goal": "", "home_m": [],
                "wm_ckpt_sha256": _sha256(ck), "wm_ckpt": str(ck), "run_cfg": str(rc), "data_dir": str(dd), "split": split,
                "starts": str(sp), "starts_sha256": _sha256(sp), "sets": want, "warmup_len": WARMUP_LEN,
                "source": f"from-bim8-starts:{sp}@{','.join(want)}", "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    # CHANGED (ADDED 2026-11-26): the two-arm bank
    bm = sub.add_parser("from-bim8-starts", help="bake a two-arm (bim8) RoboTwin bank from a physics starts file")
    bm.add_argument("--starts", required=True, help="sim/robotwin/starts/<task>.json of the simulator line")
    bm.add_argument("--data_dir", required=True, help="the world model's training cache (the starts' index is into its split)")
    bm.add_argument("--out", required=True)
    bm.add_argument("--wm_ckpt", required=True)
    bm.add_argument("--run_cfg", required=True, help="the STAGE-2 run dir")
    bm.add_argument("--sets", default="train", help="comma list of the starts' sets, e.g. train or train,eval")
    bm.add_argument("--split", default="train")
    bm.add_argument("--device", default="cuda:0")
    rw = sub.add_parser("from-robotwin-selection", help="bake a RoboTwin bank from a selection.json (or --kind)")
    rw.add_argument("--selection", default=None, help="rl/dice/convert_robotwin.py selection.json; omit with --kind")
    rw.add_argument("--out", required=True)
    rw.add_argument("--wm_ckpt", default=None, help="default: rl/dice/robotwin_wm_wrapper.DEFAULTS")
    rw.add_argument("--run_cfg", default=None, help="the STAGE-2 run dir; default: DEFAULTS")
    rw.add_argument("--data_dir", default=None, help="the IWS training cache; default: convert_robotwin.DEFAULT_DATA")
    rw.add_argument("--estimator", default=None, help="BottlePose ckpt; default: collect.teleop_ee8_wm.DEFAULT_ESTIMATOR")
    rw.add_argument("--split", default=None)
    rw.add_argument("--kind", default=None, help="without --selection: every episode of this kind")
    rw.add_argument("--device", default="cuda:0")
    b = sub.add_parser("build", help="assemble a bank from a real_starts diagnostics directory")
    b.add_argument("--src", required=True)
    b.add_argument("--set", required=True, help="set name, e.g. th140")
    b.add_argument("--out", required=True)
    b.add_argument("--goal", required=True, help="goal .pt path recorded in the manifest")
    b.add_argument("--wm_ckpt", default=None, help="checkpoint the windows were encoded with (sha256 recorded)")
    f = sub.add_parser("from-demos", help="the starts the saved demos used, one per episode (BC eval / RL resets)")
    f.add_argument("--runs", required=True, help="directory of ep*.summary.json written by collect.teleop_wm")
    f.add_argument("--out", required=True)
    r = sub.add_parser("from-reset-set", help="bake a MuJoCo reset set's draws (no MuJoCo at train time)")
    r.add_argument("--reset_set", required=True, help="env/reset_sets.py json (goal noise must be 0)")
    r.add_argument("--out", required=True)
    r.add_argument("--wm_ckpt", default=None, help="encoder checkpoint; default = wm_wrapper's")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--image_size", type=int, default=128)
    r.add_argument("--frame_stride", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "from-bim8-starts":                     # CHANGED (ADDED 2026-11-26)
        m = from_bim8_starts(a.starts, a.data_dir, a.out, a.wm_ckpt, a.run_cfg, a.sets, a.split, a.device)
    elif a.cmd == "build":
        m = build(a.src, a.set, a.out, a.goal, a.wm_ckpt)
    elif a.cmd == "from-robotwin-selection":
        m = from_robotwin_selection(a.selection, a.out, a.wm_ckpt, a.run_cfg, a.data_dir, a.estimator, a.device,
                                    a.split, a.kind)
    elif a.cmd == "from-reset-set":
        m = from_reset_set(a.reset_set, a.out, a.wm_ckpt, a.device, a.image_size, a.frame_stride)
    else:
        m = from_demos(a.runs, a.out)
    bank = StartBank.load(m)
    print(f"[start_bank] {m}: {len(bank)} draws, windows {tuple(bank.z.shape[1:])} / {tuple(bank.a.shape[1:])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
