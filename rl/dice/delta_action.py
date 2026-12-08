"""delta_action.py (2026-11-19) -- the policy acts in INCREMENTS of the current pose. This is the ONLY action interface of the
BC / RL code: the absolute-target interface was removed.

User 11-19: "改成增量吧，先把diff给我看，然后包括pushT mujoco和pushT iws在内所有的RL finetune全都得重新跑", then
"diff落地，彻底删除之前的绝对值方法，只保留跟dice rl一样的增量".

WHY. Our BC / RL action was the ABSOLUTE target (the world model consumes absolute end-effector positions, and the demos, the BC
and the RL inherited that interface). The target is the current pose plus one small step, so (1) copying the pose the policy is
given as `state` already explains ~99.5 % of the action and the BC has little reason to read the image, and (2) the residual and
its BC penalty live in units where 0.02 is 3-6 mm, more than a demo's own step. DICE-RL's robomimic setting acts in increments
(robosuite OSC_POSE, control_delta): the action IS the step. This module gives our envs that interface. There is no switch:
an env's step() refuses to run without a delta_meta.json, the BC / RL agents refuse a dataset that is not an increment
dataset, and the converters write increment datasets only. What stays absolute is what must be: the command the simulator /
world model consumes (each env's step_abs, used by the teleop and by step() itself after the conversion).

THE CONVENTION (the same in the dataset and in every env):
    ref        the pose the env reports as `state`, in the ACTION's layout and normalised units, at the moment the action is
               applied (PushT / lift pot: the state itself; bottle: the state's quaternion mapped to the action's axis-angle)
    increment  d = clip(a_policy[dims], -clip, clip)                 robomimic's controller clips its input to [-1, 1]
    target     a_abs[dims] = ref[dims] + scale * d                   every other dim (the grippers) keeps its absolute meaning
`scale` is one number per increment dim in the env's NORMALISED absolute units, i.e. "1.0 of the policy's action = this much
motion per env step" = the BOUNDARY of one step (the clip). It is a per-dataset choice, stated when the dataset is made
(--pos-mm / --rot-deg for the RoboTwin tasks, --norm-step for PushT; no defaults) and recorded in delta_meta.json. The absolute
target then goes through the env's own existing path unchanged (workspace clip, quaternion renormalisation, controller).
Each step of a 4-step chunk is relative to the pose at ITS OWN step (the env applies them one by one), so any 4 consecutive rows
of a demo are a valid chunk -- what DICE's dataset and replay buffer assume.

FILES. An increment dataset = a DICE dataset whose `actions` are increments, plus delta_meta.json (this module's DeltaSpec and
what it was made from). The converters (rl/dice/convert.py, rl/dice/convert_robotwin.py) write it directly. The envs take
env.specific.delta_action = that file; BC and RL cfgs both name it, so every evaluator that builds an env from a cfg applies the
same conversion, and rl.dice.agents checks that the dataset a run trains on was made with the same file's numbers.
THE RECORD OF WHAT A POLICY WAS TRAINED WITH (so nothing depends on a dataset directory still being where it was):
    BC run   <run>/delta_meta.json, written when the run starts (record_run); the BC evaluators read it (spec_of_bc_ckpt)
    RL run   the numbers themselves replace the path in the run's cfg (inline_spec), so the cfg saved inside every checkpoint
             carries them (spec_of_rl_cfg); at start the run also checks that its frozen BC was trained with the same numbers
             (check_bc_run) -- an absolute-target BC under an increment RL would be silently wrong
A checkpoint without such a record was trained on absolute targets (before 2026-11-19) and is refused by this code.

MIGRATION of a dataset converted before 2026-11-19 (absolute actions; the demos need not be recorded again):
    python -m rl.dice.delta_action --src <absolute dataset dir> --out <new dir> --task pusht|lp|hb|ab
           --pos-mm <mm> [--rot-deg <deg>] | --norm-step <normalised units>   [--action-rep <aa_meta.json>]      (see main)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
META_NAME = "delta_meta.json"
REMOVED = ("policies act in increments only (the absolute-target action interface was removed on 2026-11-19): give "
           "env.specific.delta_action = the dataset's delta_meta.json (rl/dice/delta_action.py)")
OLD_CKPT = ("it was trained on absolute targets (before 2026-11-19) or copied without the record; this code steps envs with "
            "increments only -- evaluate it with the code tree it was trained in")


@dataclass(frozen=True)
class DeltaSpec:
    dims: tuple                 # the action dims that are increments
    scale: tuple                # per dim of `dims`: normalised absolute units per 1.0 of the policy's action
    clip: float = 1.0           # the increment is clipped to [-clip, clip] before it is applied

    def __post_init__(self):
        d, s = tuple(int(i) for i in self.dims), tuple(float(x) for x in self.scale)
        if not d or len(d) != len(s) or len(set(d)) != len(d) or min(d) < 0:
            raise ValueError(f"delta spec: dims {self.dims} / scale {self.scale} must be non-empty, distinct and of one length")
        if not (all(x > 0 for x in s) and float(self.clip) > 0):
            raise ValueError(f"delta spec: scale {self.scale} and clip {self.clip} must be > 0")
        object.__setattr__(self, "dims", d)
        object.__setattr__(self, "scale", s)
        object.__setattr__(self, "clip", float(self.clip))

    # ---- the two directions --------------------------------------------------------------------------------------------------
    def to_abs(self, a, ref):
        """policy action(s) (..., A) + ref (..., A) -> absolute action(s) (..., A), float64. Nothing else is clipped here."""
        out = np.array(a, dtype=np.float64, copy=True)
        ref = np.asarray(ref, np.float64)
        idx = list(self.dims)
        out[..., idx] = ref[..., idx] + np.asarray(self.scale) * np.clip(out[..., idx], -self.clip, self.clip)
        return out

    def to_delta(self, a_abs, ref, clip: bool = True):
        """absolute action(s) + ref -> the policy action(s) (the dataset conversion); clip=False returns the raw increments."""
        out = np.array(a_abs, dtype=np.float64, copy=True)
        ref = np.asarray(ref, np.float64)
        idx = list(self.dims)
        d = (out[..., idx] - ref[..., idx]) / np.asarray(self.scale)
        out[..., idx] = np.clip(d, -self.clip, self.clip) if clip else d
        return out

    # ---- storage -------------------------------------------------------------------------------------------------------------
    def to_json(self) -> dict:
        return dict(kind="delta", dims=list(self.dims), scale=list(self.scale), clip=self.clip)

    @classmethod
    def from_json(cls, d: dict) -> "DeltaSpec":
        if d.get("kind") != "delta":
            raise ValueError(f"not a delta spec: {d}")
        return cls(dims=tuple(d["dims"]), scale=tuple(d["scale"]), clip=float(d.get("clip", 1.0)))


def load_meta(src) -> dict | None:
    """env.specific.delta_action -> the meta dict (kind / task / dims / scale / clip ...), or None when it is not given.
    `src` is a delta_meta.json, the dataset directory that holds it (a relative path is taken from the repo root), or the
    inline form (a mapping: what inline_spec wrote into a finetune run's cfg)."""
    if src is None:
        return None
    if isinstance(src, Mapping):                        # dict or an omegaconf DictConfig
        return {k: (list(v) if k in ("dims", "scale") else v) for k, v in src.items()}
    if str(src) == "" or str(src).lower() == "none":
        return None
    p = Path(str(src))
    p = p if p.is_absolute() else REPO_ROOT / p
    p = p / META_NAME if p.is_dir() else p
    if not p.is_file():
        raise FileNotFoundError(f"delta_action: {p} does not exist (expected the {META_NAME} of an increment dataset, written by "
                                f"rl.dice.convert / rl.dice.convert_robotwin / rl.dice.delta_action)")
    return json.loads(p.read_text())


def load_spec(src, task: str | None = None) -> DeltaSpec | None:
    """env.specific.delta_action -> DeltaSpec; None when it is not given (such an env can be built and reset, its step()
    refuses). `task` (pusht | lp | hb | ab) = the env that loads it: a spec made for another task is refused (its dims and
    scales would be silently wrong)."""
    meta = load_meta(src)
    if meta is None:
        return None
    if task is not None and meta.get("task") not in (None, task):
        raise ValueError(f"delta_action {src if not isinstance(src, Mapping) else '(inline)'} was made for task "
                         f"{meta.get('task')!r}, this env is {task!r}")
    return DeltaSpec.from_json(meta)


def inline_spec(src) -> dict:
    """The numbers of env.specific.delta_action as a plain dict, for a cfg that is saved inside checkpoints."""
    meta = load_meta(src)
    if meta is None:
        raise ValueError(REMOVED)
    out = DeltaSpec.from_json(meta).to_json()
    out["task"] = meta.get("task")
    return out


def require_spec(spec: DeltaSpec | None, who: str) -> DeltaSpec:
    """The spec an env's step() needs; a clear refusal when the env was built without one."""
    if spec is None:
        raise RuntimeError(f"{who}: {REMOVED}")
    return spec


def check_dataset(data_dir, spec: DeltaSpec, who: str) -> None:
    """A run trains on INCREMENTS made with the env's own numbers: <data_dir>/delta_meta.json must exist and hold `spec`."""
    p = Path(str(data_dir)) / META_NAME
    if not p.is_file():
        raise ValueError(f"{who}: {data_dir} is not an increment dataset (no {META_NAME}). Datasets converted before 2026-11-19 "
                         f"hold absolute targets; migrate them with `python -m rl.dice.delta_action --src ... --out ...`")
    got = DeltaSpec.from_json(json.loads(p.read_text()))
    if got != spec:
        raise ValueError(f"{who}: {p} was made with {got.to_json()}, the env's delta_action holds {spec.to_json()}")


# ---- the record of what a policy was trained with (module text) --------------------------------------------------------------------
def run_meta_path(ckpt_path) -> Path:
    """<run>/delta_meta.json for a BC checkpoint <run>/checkpoint/state_N.pt."""
    return Path(str(ckpt_path)).resolve().parent.parent / META_NAME


def record_run(logdir, src) -> Path:
    """A BC run's record: <logdir>/delta_meta.json = the meta of the dataset it trains on."""
    meta = load_meta(src)
    if meta is None:
        raise ValueError(REMOVED)
    DeltaSpec.from_json(meta)                              # refuse a malformed one before it is copied
    out = Path(str(logdir)) / META_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1) + "\n")
    return out


def spec_of_bc_ckpt(ckpt_path, override=None) -> dict:
    """The increments a BC checkpoint was trained with, in the inline form: `override` (an evaluator's --delta-action: a
    delta_meta.json or a dataset dir) or the run's own record."""
    if override is not None:
        return inline_spec(override)
    p = run_meta_path(ckpt_path)
    if not p.is_file():
        raise ValueError(f"{ckpt_path}: no {META_NAME} in its run directory {p.parent} -- {OLD_CKPT} (or pass the dataset's "
                         f"{META_NAME} explicitly)")
    return inline_spec(p)


def spec_of_rl_cfg(cfg, what) -> dict:
    """The increments an RL checkpoint was trained with: env.specific.delta_action of the cfg saved inside it."""
    node = cfg
    for k in ("env", "specific", "delta_action"):
        node = node.get(k, None) if node is not None and hasattr(node, "get") else None
    if node is None:
        raise ValueError(f"{what}: its saved cfg has no env.specific.delta_action -- {OLD_CKPT}")
    return inline_spec(node)


def check_bc_run(base_policy_path, spec: DeltaSpec, who: str) -> None:
    """An RL run's frozen BC must have been trained with the run's own increments (the BC run's record)."""
    p = run_meta_path(base_policy_path)
    if not p.is_file():
        raise ValueError(f"{who}: the base policy {base_policy_path} has no {META_NAME} in its run directory {p.parent} -- "
                         f"it was trained on absolute targets (before 2026-11-19); retrain the BC on the increment dataset")
    got = DeltaSpec.from_json(json.loads(p.read_text()))
    if got != spec:
        raise ValueError(f"{who}: the base policy was trained with {got.to_json()} ({p}), this run uses {spec.to_json()}")


# ---- the dataset conversion ------------------------------------------------------------------------------------------------------
def task_layout(task: str, pos_mm: float | None = None, rot_deg: float | None = None, norm_step: float | None = None,
                action_rep: str | None = None):
    """-> (DeltaSpec, ref_fn(states) -> the states in the action's layout, a dict of human-readable units).
    The boundary of one step has no default: pos_mm (RoboTwin tasks), rot_deg (bottle), norm_step (PushT) must be stated."""
    need = dict(pusht=("norm_step",), lp=("pos_mm",), hb=("pos_mm",), ab=("pos_mm", "rot_deg")).get(task)
    if need is None:
        raise ValueError(f"task {task!r}: expected pusht | lp | hb | ab")
    given = dict(pos_mm=pos_mm, rot_deg=rot_deg, norm_step=norm_step)
    missing = [k for k in need if given[k] is None]
    if missing:
        raise ValueError(f"task {task}: the increment boundary {missing} must be given (no default)")
    if task == "pusht":                               # 4-d pusher positions; state and action share one affine and one layout
        spec = DeltaSpec(dims=(0, 1, 2, 3), scale=(float(norm_step),) * 4)
        return spec, (lambda s: np.asarray(s, np.float64)), dict(step_normalised_units=float(norm_step))
    try:                                              # the RoboTwin tasks: metres -> normalised units through the task's affine
        from sim.robotwin.spec import TaskSpec
    except ModuleNotFoundError as e:
        raise ValueError(f"task {task}: this code tree has no sim/robotwin (the RoboTwin physics tasks live in the simulator "
                         f"code line); only pusht is available here") from e
    ts = TaskSpec(task)
    if task in ("lp", "hb"):                          # [xL yL zL gL xR yR zR gR]: positions are increments, grippers absolute
        dims = (0, 1, 2, 4, 5, 6)
        spec = DeltaSpec(dims=dims, scale=tuple(float(pos_mm) / 1000.0 * ts.scale[list(dims)]))
        return spec, (lambda s: np.asarray(s, np.float64)), dict(pos_mm=pos_mm)
    if task == "ab":                                  # action [x y z rx ry rz g] (axis-angle), state [x y z qw qx qy qz g]
        from sim.robotwin.aa_rep import AxisAngleRep
        aa = AxisAngleRep.load(action_rep) if action_rep else ts.aa
        if not (np.allclose(aa.scale, ts.scale) and np.allclose(aa.offset, ts.offset)):
            raise ValueError(f"{action_rep}: its ee8 affine differs from sim/robotwin/specs/ab.json")
        rot = float(np.radians(rot_deg)) / aa.half    # the axis-angle dims are rotation-vector radians / half
        spec = DeltaSpec(dims=(0, 1, 2, 3, 4, 5), scale=tuple(float(pos_mm) / 1000.0 * ts.scale[0:3]) + (rot,) * 3)
        return spec, aa.from_ee8, dict(pos_mm=pos_mm, rot_deg=rot_deg, q_ref_wxyz=aa.q_ref.tolist(), half_range_rad=aa.half)
    raise AssertionError(task)


def convert_arrays(states, actions_abs, spec: DeltaSpec, ref_fn):
    """Per-row absolute targets + the rows' own states -> (increments clipped to the boundary, float64; statistics).
    The converters call this on the arrays they are about to write; the migration below on an old dataset's arrays."""
    states, actions = np.asarray(states, np.float64), np.asarray(actions_abs, np.float64)
    ref = np.asarray(ref_fn(states), np.float64)
    if ref.shape != actions.shape:
        raise ValueError(f"the states in the action layout are {ref.shape}, the actions {actions.shape}")
    raw = spec.to_delta(actions, ref, clip=False)
    new = spec.to_delta(actions, ref, clip=True)
    back = spec.to_abs(new, ref)
    idx = list(spec.dims)
    over = np.abs(raw[:, idx]) > spec.clip + 1e-9
    stats = dict(rows=int(len(actions)), rows_clipped=int(over.any(1).sum()), share_clipped=round(float(over.any(1).mean()), 5),
                 abs_increment_before_clip={str(d): [round(float(v), 4) for v in np.percentile(np.abs(raw[:, d]), [50, 90, 99, 99.9, 100])]
                                            for d in idx},
                 percentiles=[50, 90, 99, 99.9, 100],
                 # the absolute target the clipped increments stand for vs the demo's own target, on the rows that were not clipped
                 round_trip_max_error=float(np.abs(back - actions)[~over.any(1)].max()) if (~over.any(1)).any() else None)
    return new, stats


def write_meta(out_dir, spec: DeltaSpec, task: str, units: dict, source: str, stats: dict) -> dict:
    meta = dict(spec.to_json(), task=task, units=units, source=str(source),
                reference="the row's own state in the action's layout (the pose the env reports when the action is applied)",
                stats=stats)
    (Path(out_dir) / META_NAME).write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def print_stats(tag: str, spec: DeltaSpec, units: dict, stats: dict) -> None:
    print(f"[{tag}] actions are INCREMENTS on dims {list(spec.dims)}, 1.0 = {units}; rows beyond +-{spec.clip} (clipped): "
          f"{stats['rows_clipped']} of {stats['rows']} ({100 * stats['share_clipped']:.2f} %)")
    for d, q in stats["abs_increment_before_clip"].items():
        print(f"[{tag}]   dim {d}: |increment| p50 {q[0]} p90 {q[1]} p99 {q[2]} p99.9 {q[3]} max {q[4]}")


def convert_dataset(src: Path, out: Path, spec: DeltaSpec, ref_fn, units: dict, task: str) -> dict:
    """MIGRATION. <src>/train.npz (absolute actions, converted before 2026-11-19) -> <out>/train.npz (increments on spec.dims) +
    <out>/delta_meta.json; every other array and file of <src> is copied unchanged (rewards, terminals, images, relabel.json,
    normalization.npz, ...)."""
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        raise SystemExit("--out must differ from --src")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    if (src / META_NAME).exists():
        raise SystemExit(f"{src} already is an increment dataset ({META_NAME})")
    z = np.load(src / "train.npz")
    data = {k: z[k] for k in z.files}
    new, stats = convert_arrays(data["states"], data["actions"], spec, ref_fn)
    stats["demos"] = int(len(data["traj_lengths"]))
    data["actions"] = new.astype(data["actions"].dtype)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "train.npz", **data)
    for f in sorted(src.iterdir()):
        if f.is_file() and f.name != "train.npz":
            shutil.copy2(f, out / f.name)
    return write_meta(out, spec, task, units, str(src.resolve()), stats)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="a dataset dir converted before 2026-11-19 (train.npz with absolute actions)")
    ap.add_argument("--out", required=True, help="the increment dataset dir to write (must not exist or be empty)")
    ap.add_argument("--task", required=True, choices=("pusht", "lp", "hb", "ab"))
    ap.add_argument("--pos-mm", type=float, default=None, help="RoboTwin tasks: the boundary of one step per axis, mm (no default)")
    ap.add_argument("--rot-deg", type=float, default=None, help="bottle: the boundary of one step's rotation, deg (no default)")
    ap.add_argument("--norm-step", type=float, default=None, help="PushT: the boundary of one step, normalised units (no default)")
    ap.add_argument("--action-rep", default=None, help="bottle: the BC's aa_meta.json (default: the spec's axis-angle frame)")
    a = ap.parse_args(argv)
    try:
        spec, ref_fn, units = task_layout(a.task, a.pos_mm, a.rot_deg, a.norm_step, a.action_rep)
    except ValueError as e:
        ap.error(str(e))
    meta = convert_dataset(Path(a.src), Path(a.out), spec, ref_fn, units, a.task)
    st = meta["stats"]
    print(f"[delta] {a.task}: {st['demos']} demos, {st['rows']} rows -> {a.out}; round-trip error on the unclipped rows "
          f"{st['round_trip_max_error']:.2e}")
    print_stats("delta", spec, units, st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
