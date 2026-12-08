#!/usr/bin/env python
"""eval_physics_rl.py -- = eval_physics_bc.py for a DICE-RL checkpoint (model_step_N.pth): the policy = the checkpoint's residual agent read as the IWS evaluation reads
it (rl.dice.evaluate_residual.load_model + residual_action, max_q_min, 16 samples, act_steps of its config); its increment spec = the
checkpoint's env.specific.delta_action (the BC's delta_meta.json). Everything else (starts, frames, controller, success) unchanged.
Original docstring:
the move_pillbottle_pad BC closed-loop IN
ROBOTWIN (physics) from the same 25 starts as the IWS evaluation: each start = render_starts.py's set-up (forced scene: bottle model 1 at
(bx, by), pad at (-0.25, -0.20), seed; preroll through VIA to READY with the gripper open, then the 12-frame hold of the bank), then the BC
for --cap steps: every 4 steps one chunk from (the last frame, processed as the training data: stored JPEG -> INTER_AREA 128 -> Jpeg2k(50),
and act4 = achieved link6 xyz + gripper, normalised with the world model's affine); each step's increment is added to the pose the arm has
REACHED (the physics envs' convention), the gripper target absolute; the target goes through the recorder's workspace clip and the arm's
driver (mp_sim.Recorder.step). Success = RoboTwin's own check_success at any step (success_any) / at the last step (success_end).
Results are appended per start to OUT.jsonl (a rerun after a render hang continues); OUT.json = the summary when all starts are done.
usage (robotwin_sim python, env of sim/move_pillbottle_pad/env.sh, PYTHONPATH = sim/move_pillbottle_pad + the repository + external/dice-rl;
  phys_watch.sh shows the whole line):
  eval_physics_rl.py --ckpt RL_CKPT --data ... [--strategy max_q_min --num-samples 16]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
os.environ.setdefault("MP_OUT", "/tmp/mp_eval_physics_out")
import mpcollect as C                                     # noqa: E402  (mp_sim + the lift-pot layers)
from convert_mp import frame128, codec                    # noqa: E402
from rl.dice import delta_action as DA                    # noqa: E402
M = C.M


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ckpt", "--data", "--bank", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--cap", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--starts", default=None, help="CHANGED (12-01 22:4x): comma list of start numbers (default all)")
    ap.add_argument("--save_dir", default=None, help="CHANGED (12-01 22:4x): save each start's processed 128 px frames + act4 (videos)")
    ap.add_argument("--strategy", default="max_q_min"); ap.add_argument("--num-samples", type=int, default=16)   # CHANGED (RL)
    a = ap.parse_args(); dev = "cuda:0"; out = Path(a.out)
    run = Path(a.ckpt).resolve().parent   # CHANGED (RL): the RL run dir
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    from rl.dice.evaluate_residual import load_model, residual_action   # CHANGED (RL): as eval_rl.py
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]
    policy, step = load_model(Path(a.ckpt), dev); act_steps = int(cfg.act_steps); assert act_steps == 4, act_steps
    spec = DA.load_spec(OmegaConf.to_container(cfg.env.specific, resolve=True)["delta_action"], task="mp")   # = mp_wm_wrapper.DELTA_TASK (not imported: it needs the WM core)
    aff = json.load(open(Path(a.data) / "convert_meta.json"))["affine"]; sc, of = np.array(aff["scale"]), np.array(aff["offset"])
    starts = json.load(open(Path(a.bank) / "bank.json"))["starts"]
    done = {json.loads(l)["start"] for l in open(f"{out}.jsonl")} if Path(f"{out}.jsonl").exists() else set()
    J = codec(); C.L.rt_sim.boot(); args = M.load_args(); env = M.make_env(); ws = C.workspace()
    for s in starts:
        if s["start"] in done or (a.starts and s["start"] not in [int(x) for x in a.starts.split(",")]):
            continue
        t0 = time.time(); bx, by = s["bottle"]; px, py = s["pad"]
        M.setup(env, args, s["seed"], [1, bx, by, px, py])
        drv = M.BiDriver(env); drv.reset(); quat = M.WRIST_DEFAULT
        start = ws.clip(np.array([C.SX * C.READY[0], C.READY[1], C.READY[2]]))
        M.preroll(env, drv, quat, start, via=np.array([C.SX * C.VIA[0], C.VIA[1], C.VIA[2]]), g=1.0)
        rec = M.Recorder(env, drv, quat, ws); M.hold(rec, 12, "start")
        first, chunk, succ = -1, None, False
        for t in range(a.cap):
            cur = np.asarray(rec.S["act4"][-1], np.float64) * sc + of
            if t % 4 == 0:
                fr = J.decode(J.encode(frame128(bytes(rec.S["frame"][-1]))))
                torch.manual_seed(a.seed * 100_003 + s["start"] * 1009 + t)
                chunk = residual_action(policy, dict(state=cur.astype(np.float32)[None], rgb=np.ascontiguousarray(fr)[None]), a.strategy,
                                        act_steps, step, a.num_samples, dev)[0]   # CHANGED (RL): (4, 4) increments, the env's step input
            raw = (spec.to_abs(chunk[t % 4], cur) - of) / sc
            info = rec.step(p=raw[:3], g=float(np.clip(raw[3], 0.0, 1.0)), phase="hold")
            succ = bool(info["success_now"])
            if succ and first < 0:
                first = t + 1
        b = M.bottle_state(env); pad = M.pad_pos(env)
        r = dict(start=s["start"], split=s["split"], success_any=first > 0, first_success=first, success_end=succ,
                 bottle_pad_cm=round(float(np.hypot(*(b["p"][:2] - pad[:2])) * 100), 1), upright=round(float(b["up"]), 3),
                 bottle_moved_cm=round(float(np.hypot(*(b["p"][:2] - np.array([bx, by]))) * 100), 1),
                 closed_steps=int(sum(1 for x in rec.T["target"] if x[3] < 0.5)), wall_s=round(time.time() - t0, 1))
        if a.save_dir:   # CHANGED (12-01 22:4x): from the last hold frame (the policy's first input) on, processed as the policy saw them
            Path(a.save_dir).mkdir(parents=True, exist_ok=True)
            fr_all = np.stack([J.decode(J.encode(frame128(bytes(b)))) for b in rec.S["frame"][12:]])
            np.savez_compressed(Path(a.save_dir) / f"start{s['start']:02d}.npz", frames=fr_all, act4=np.asarray(rec.S["act4"][12:]),
                                succ=np.asarray(rec.T["succ_now"][12:], bool), bottle_up=np.asarray(rec.S["bottle_up"][12:]),
                                target=np.asarray(rec.T["target"][12:]), track_mm=np.asarray(rec.T["track_mm"][12:]),   # CHANGED (12-03): the commanded
                                c_bottle_arm=np.asarray(rec.T["c_bottle_arm"][12:]))   # (clipped) target, tracking error, bottle-arm contacts per step
        with open(f"{out}.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[physics] start {s['start']:02d} {s['split']}: success_any {r['success_any']} (step {first}) end {succ} | bottle-pad {r['bottle_pad_cm']} cm "
              f"up {r['upright']} | {r['wall_s']} s", flush=True)
    rows = [json.loads(l) for l in open(f"{out}.jsonl")]
    summ = {sp: dict(n=sum(1 for r in rows if sp == "all" or r["split"] == sp),
                     success_any=sum(r["success_any"] for r in rows if sp == "all" or r["split"] == sp),
                     success_end=sum(r["success_end"] for r in rows if sp == "all" or r["split"] == sp)) for sp in ("train", "heldout", "all")}
    json.dump(dict(ckpt=str(a.ckpt), step=step, strategy=a.strategy, cap=a.cap, seed=a.seed, summary=summ, episodes=rows), open(f"{out}.json", "w"), indent=1)   # CHANGED (RL): + step, strategy
    print(f"[physics] {Path(a.ckpt).name} ({run.name}): " + " | ".join(f"{k} any {v['success_any']}/{v['n']} end {v['success_end']}" for k, v in summ.items()), flush=True)


if __name__ == "__main__":
    main()
