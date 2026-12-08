"""One definition of a "reset draw" (start-pose + goal-pose perturbation) and of a reset SET
(a fixed list of N draws). CHANGED (2026-09-27): a set is realised in exactly two places:

    rl/dice/wrapper.py          MuJoCo eval env   -> reset(options={"reset_idx": i}) renders draw i live
    env/start_bank.py           from-reset-set    -> bakes every draw ONCE (env/mj_warmup.py) into the
                                                     START BANK the WM env (rl/dice/wm_wrapper.py) and the
                                                     WM collector (collect/teleop_wm.py) reset from

so the same draw means the same start in both domains (50/50 + 20/20 draws checked bit-identical
between the live render and the bank on 2026-09-27). The WM side never samples a draw itself.

A draw::

    {"start_dpx": [dx, dy], "start_dth_deg": dth, "goal_dpx": [dx, dy], "goal_dth_deg": dth}

Units: WM-frame pixels (128 px frame) and screen degrees, i.e. the calibration's pixel
space. Start noise is applied to the T's MuJoCo free joint by ``apply_start_noise`` (the
2026-08 collector's centroid-exact method); goal noise perturbs the goal dict
(``perturbed_goal``). Banks are baked from sets with zero goal noise (the goal is fixed).

A reset SET is a JSON file::

    {"kind": "iws_pusht_reset_set", "noise": {start_pos, start_ang, goal_pos, goal_ang},
     "base_goal": <goal .pt path>, "initial_hdf5": ..., "initial_frame": 45,
     "source": "sample:seed=..."|"demos:<dir>", "draws": [draw, ...], ...}

Two ways to make one (``python -m env.reset_sets ...``):
    sample      N fresh uniform draws from the ranges with a dedicated seed -- a new task's
                starts (then bake them: python -m env.start_bank from-reset-set) or a fixed
                MuJoCo evaluation set (same distribution, different realisations)
    from-demos  the draws of the episodes a demo directory contributed to BC (done AND
                final box distance <= --box_tol, the same filter rl/dice/convert.py applies);
                reads the 2026-08 collectors' ``noise_draw`` summaries
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

NOISE_DEFAULT = dict(start_pos=5.0, start_ang=30.0, goal_pos=5.0, goal_ang=30.0)
DRAW_KEYS = ("start_dpx", "start_dth_deg", "goal_dpx", "goal_dth_deg")
KIND = "iws_pusht_reset_set"


def _wrap_deg(t: float) -> float:
    return float((t + 180.0) % 360.0 - 180.0)


# -- a single draw ------------------------------------------------------------


def sample_draw(rng: np.random.Generator, noise: dict | None = None,
                nominal: dict | None = None) -> dict:
    """Uniform draw in the box. Same call order as the 2026-08 MuJoCo collector's original
    ``_sample_draw`` (start x, start y, start theta, goal x, goal y, goal theta), so the
    same rng state yields the same draw it always did.

    CHANGED (ADDED 2026-08-22): ``nominal`` shifts the CENTRE of the start box. Until now
    every task shared one start (the base frame) and differed by its goal, so the box was
    always centred on zero. The centre-goal family inverts that: both tasks share the goal
    (the image centre) and differ by where the T starts, e.g.

        nominal = {"start_dpx": [-26.42, -30.95]}      # task1, T at (44, 36)

    The draw stays absolute (offsets from the base frame), so no consumer changes: the
    wrapper's apply_start_noise sees a large start_dpx and realises it exactly as before.
    With nominal=None the function is byte-identical to the previous behaviour.
    """
    n = dict(NOISE_DEFAULT, **(noise or {}))
    nom = dict(zero_draw(), **(nominal or {}))
    u = rng.uniform
    return {
        "start_dpx": [nom["start_dpx"][0] + float(u(-n["start_pos"], n["start_pos"])),
                      nom["start_dpx"][1] + float(u(-n["start_pos"], n["start_pos"]))],
        "start_dth_deg": nom["start_dth_deg"] + float(u(-n["start_ang"], n["start_ang"])),
        "goal_dpx": [nom["goal_dpx"][0] + float(u(-n["goal_pos"], n["goal_pos"])),
                     nom["goal_dpx"][1] + float(u(-n["goal_pos"], n["goal_pos"]))],
        "goal_dth_deg": nom["goal_dth_deg"] + float(u(-n["goal_ang"], n["goal_ang"])),
    }


def zero_draw() -> dict:
    return {"start_dpx": [0.0, 0.0], "start_dth_deg": 0.0,
            "goal_dpx": [0.0, 0.0], "goal_dth_deg": 0.0}


def validate_draw(d: dict) -> dict:
    missing = [k for k in DRAW_KEYS if k not in d]
    if missing:
        raise KeyError(f"reset draw is missing {missing}: {d}")
    return {"start_dpx": [float(d["start_dpx"][0]), float(d["start_dpx"][1])],
            "start_dth_deg": float(d["start_dth_deg"]),
            "goal_dpx": [float(d["goal_dpx"][0]), float(d["goal_dpx"][1])],
            "goal_dth_deg": float(d["goal_dth_deg"])}


def perturbed_goal(base_goal: dict, draw: dict) -> dict:
    """Goal dict shifted by the draw. Verbatim the 2026-08 MuJoCo collector's _perturbed_goal (collect/teleop_mujoco.py, deleted 2026-09-27)."""
    g = base_goal
    th = _wrap_deg(float(np.degrees(np.arctan2(g["sin_theta"], g["cos_theta"])))
                   + draw["goal_dth_deg"])
    r = np.radians(th)
    return {"cx": g["cx"] + draw["goal_dpx"][0], "cy": g["cy"] + draw["goal_dpx"][1],
            "sin_theta": float(np.sin(r)), "cos_theta": float(np.cos(r)),
            "theta_deg": th}


def apply_start_noise(executor, calib, draw: dict) -> None:
    """Shift the T free joint of a FastExecutor so its pixel CENTROID moves by exactly
    ``draw['start_dpx']`` and its screen angle by ``draw['start_dth_deg']``.
    Verbatim the 2026-08 MuJoCo collector's _apply_start_noise (collect/teleop_mujoco.py, deleted 2026-09-27). The calibration's w-term (centroid offset)
    rotates with yaw, so a yaw change alone moves the centroid; compensate it:
        centroid_px = A @ [x, y] + R(phi) @ w + c,  phi = yaw_sign * yaw
        [x2, y2] = [x1, y1] + A^-1 @ (dpx + (R(phi1) - R(phi2)) @ w)
    Leaves qvel zeroed and the executor's PID velocity state reset; no settle steps.
    """
    ex = executor
    ph = ex._physics
    a = ex._t_adr
    a00, a01, a10, a11 = calib.A
    A_inv = np.linalg.inv(np.array([[a00, a01], [a10, a11]]))
    x, y, yaw = ex.get_t_pose()
    # screen-deg -> world yaw uses the calibration's sign, same as to_pixels
    yaw2 = yaw + calib.yaw_sign * np.radians(draw["start_dth_deg"])

    def R(phi):
        c, s = np.cos(phi), np.sin(phi)
        return np.array([[c, -s], [s, c]])

    w = np.asarray(calib.w, np.float64)
    comp = (R(calib.yaw_sign * yaw) - R(calib.yaw_sign * yaw2)) @ w
    dxy_m = A_inv @ (np.asarray(draw["start_dpx"], np.float64) + comp)
    ph.data.qpos[a + 0] = x + dxy_m[0]
    ph.data.qpos[a + 1] = y + dxy_m[1]
    # pure-yaw quaternion (wxyz), z untouched: the T stays flat at its rest height
    ph.data.qpos[a + 3:a + 7] = [np.cos(yaw2 / 2), 0.0, 0.0, np.sin(yaw2 / 2)]
    ph.data.qvel[:] = 0.0
    ph.forward()
    ex.curr_vel[:] = 0.0


# -- a set of draws ------------------------------------------------------------


@dataclass
class ResetSet:
    draws: list[dict]
    noise: dict = field(default_factory=lambda: dict(NOISE_DEFAULT))
    base_goal: str = "repro_assets/goals/sim_ep2f45_left25_up5_cw100_goal.pt"
    initial_hdf5: str = "data/mujoco/pusht/val/episode_2.hdf5"
    initial_frame: int = 45
    source: str = ""
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, i: int) -> dict:
        return self.draws[int(i) % len(self.draws)]

    def to_json(self) -> dict:
        return {"kind": KIND, "n": len(self.draws), "noise": self.noise,
                "base_goal": self.base_goal, "initial_hdf5": self.initial_hdf5,
                "initial_frame": int(self.initial_frame), "source": self.source,
                **self.extra, "draws": self.draws}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=1) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ResetSet":
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        d = json.loads(p.read_text())
        if d.get("kind") != KIND:
            raise ValueError(f"{p} is not a {KIND} file (kind={d.get('kind')!r})")
        draws = [validate_draw(x) for x in d["draws"]]
        if not draws:
            raise ValueError(f"{p} has no draws")
        known = {"kind", "n", "noise", "base_goal", "initial_hdf5", "initial_frame",
                 "source", "draws"}
        return cls(draws=draws, noise=dict(d.get("noise", NOISE_DEFAULT)),
                   base_goal=d.get("base_goal", cls.base_goal),
                   initial_hdf5=d.get("initial_hdf5", cls.initial_hdf5),
                   initial_frame=int(d.get("initial_frame", cls.initial_frame)),
                   source=d.get("source", ""),
                   extra={k: v for k, v in d.items() if k not in known})


def load_reset_set(path: str | Path | None) -> ResetSet | None:
    return None if path in (None, "", "null") else ResetSet.load(path)


def sample_reset_set(n: int, seed: int, noise: dict | None = None,
                     nominal: dict | None = None, **meta: Any) -> ResetSet:
    rng = np.random.default_rng(int(seed))
    nz = dict(NOISE_DEFAULT, **(noise or {}))
    draws = [sample_draw(rng, nz, nominal) for _ in range(int(n))]
    return ResetSet(draws=draws, noise=nz, source=f"sample:seed={int(seed)}",
                    extra={"seed": int(seed),
                           # CHANGED (2026-08-22): record the start-box centre so a set
                           # can be told apart from one sampled around the base frame
                           **({"nominal": nominal} if nominal else {}), **meta})


def reset_set_from_demos(runs: str | Path, box_tol: float = 1.0,
                         require_done: bool = True) -> ResetSet:
    """The draws of the episodes that convert.py would keep (done AND final box dist <= tol)."""
    runs = Path(runs)
    files = sorted(runs.glob("ep*.summary.json"), key=lambda p: int(p.stem.split(".")[0][2:]))
    if not files:
        raise SystemExit(f"no ep*.summary.json under {runs}")
    draws, used, skipped, noise, base_goal, h5, fr = [], [], [], None, None, None, None
    for p in files:
        s = json.loads(p.read_text())
        if require_done and not s.get("done"):
            skipped.append((p.name, "not done"))
            continue
        if "noise_draw" not in s:
            skipped.append((p.name, "no noise_draw (fixed-start episode)"))
            continue
        # CHANGED (2026-09-14, user): filter on the final BOX distance, not MPD
        if float(s.get("final_box_dist", np.inf)) > box_tol:
            skipped.append((p.name, f"final box dist {s.get('final_box_dist', float('inf')):.2f} > {box_tol}"))
            continue
        draws.append(validate_draw(s["noise_draw"]))
        used.append(p.name.split(".")[0])
        noise = noise or s.get("noise_config")
        base_goal = base_goal or s.get("goal")
        h5 = h5 or s.get("initial_hdf5")
        fr = s.get("initial_frame", fr)
    if not draws:
        raise SystemExit(f"no usable episodes under {runs}: {skipped[:5]} ...")
    rs = ResetSet(draws=draws, noise=dict(noise or NOISE_DEFAULT),
                  source=f"demos:{runs}",
                  extra={"box_tol": float(box_tol), "episodes": used,
                         "skipped": [f"{a}: {b}" for a, b in skipped]})
    if base_goal:
        rs.base_goal = base_goal
    if h5:
        rs.initial_hdf5 = h5
    if fr is not None:
        rs.initial_frame = int(fr)
    return rs


# -- CLI -----------------------------------------------------------------------


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="N fresh draws with a dedicated seed (eval set)")
    s.add_argument("--n", type=int, default=32)
    s.add_argument("--seed", type=int, required=True,
                   help="use a seed no demo session used; recorded in the file")
    s.add_argument("--out", required=True)
    s.add_argument("--base_goal", default=ResetSet.base_goal,
                   help="goal .pt this set perturbs around (the consuming env asserts "
                        "its goal matches; default = the task1 goal)")
    for k, v in NOISE_DEFAULT.items():
        s.add_argument(f"--{k}", type=float, default=v)
    # CHANGED (ADDED 2026-08-22): centre of the start box. The centre-goal family starts
    # the T far from the base frame, so an eval set for it must be sampled around that
    # nominal, not around zero. Values are the same units as a draw's start_dpx
    # (pixels from the base frame's T centroid) and start_dth_deg.
    s.add_argument("--nominal_dpx", type=float, nargs=2, default=None,
                   metavar=("DX", "DY"),
                   help="start-box centre in px from the base frame, e.g. -26.4249 -30.9513")
    s.add_argument("--nominal_dth", type=float, default=0.0,
                   help="start-box centre angle offset in screen deg")
    d = sub.add_parser("from-demos", help="draws of the demos a BC dataset was built from")
    d.add_argument("--runs", required=True, help="directory of ep*.summary.json")
    d.add_argument("--out", required=True)
    d.add_argument("--box_tol", type=float, default=1.0,
                   help="same filter as rl/dice/convert.py (final box dist <= tol)")
    d.add_argument("--keep_failures", action="store_true")
    w = sub.add_parser("show", help="print a set")
    w.add_argument("path")
    return p.parse_args()


def main() -> int:
    a = _parse()
    if a.cmd == "sample":
        nominal = None
        if a.nominal_dpx is not None or a.nominal_dth:
            nominal = {"start_dpx": list(a.nominal_dpx or [0.0, 0.0]),
                       "start_dth_deg": float(a.nominal_dth)}
        rs = sample_reset_set(a.n, a.seed, {k: getattr(a, k) for k in NOISE_DEFAULT},
                              nominal=nominal)
        rs.base_goal = a.base_goal
        out = rs.save(a.out)
        print(f"[reset_sets] sampled {len(rs)} draws seed={a.seed} noise={rs.noise} "
              f"nominal={nominal} -> {out}")
    elif a.cmd == "from-demos":
        rs = reset_set_from_demos(a.runs, box_tol=(np.inf if a.keep_failures else a.box_tol))
        out = rs.save(a.out)
        print(f"[reset_sets] {len(rs)} draws from {a.runs} "
              f"(skipped {len(rs.extra['skipped'])}) -> {out}")
        for line in rs.extra["skipped"][:10]:
            print("   skipped", line)
    else:
        rs = ResetSet.load(a.path)
        print(json.dumps({k: v for k, v in rs.to_json().items() if k != "draws"}, indent=1))
        arr = np.array([[*d["start_dpx"], d["start_dth_deg"], *d["goal_dpx"],
                         d["goal_dth_deg"]] for d in rs.draws])
        print(f"n={len(rs)}  cols [sx sy sth gx gy gth]\n  min {arr.min(0).round(2)}"
              f"\n  max {arr.max(0).round(2)}\n  mean {arr.mean(0).round(2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
