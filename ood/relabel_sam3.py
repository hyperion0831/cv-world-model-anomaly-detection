"""relabel_sam3.py SRC OUT DEMO_DIR (2026-12-06): the BC dataset SRC with its rewards read by SAM3 instead of the HSV labeler (12 of the 20 up11 demos have false angle jumps > 60 deg in HSV),
for the expert half of the RL batches. Nothing else changes: states, actions, images, terminals and the increment record are copied. Same estimator settings as the RL env.
~/venvs/sam3_est python."""
import glob, json, shutil, sys
from pathlib import Path
import h5py, numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from env.pusht_assets import load_goal
from rl.dice.pusht_reward import PushTReward
from rl.dice.sam3_estimator import Sam3Estimator

if __name__ == "__main__":
    src, out, demos = (Path(a) for a in sys.argv[1:4]); goal = load_goal(REPO / "repro_assets/goals/ours_medium_up11_goal.pt"); W = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
    z = dict(np.load(src / "train.npz")); eps = sorted(demos.glob("ep*.hdf5")); lens = z["traj_lengths"].tolist(); old = np.concatenate([np.load(e.with_suffix(".meta.npz"))["reward"] for e in eps])
    assert len(eps) == len(lens) and np.array_equal(old.astype(np.float32), z["rewards"]), "the dataset's rows are not these demos in this order"
    fr = []
    for e in eps:
        with h5py.File(e) as h:
            fr.append(h["obs/images/top_pov"][:])
    assert [len(f) for f in fr] == lens; fr = np.concatenate(fr); N = len(fr); est = Sam3Estimator(W, preset="REAL", tile=3, score_thr=.05, mask_res=256, prompt="pink block", fallback=False, log_every=0); rw = PushTReward(); new, ok, bd = np.zeros(N, np.float32), np.zeros(N, bool), np.zeros(N)
    perm = np.random.default_rng(0).permutation(N)      # a page = 8 unrelated frames, as in the RL venv
    for b in range(0, N, 8):
        ix = perm[b:b + 8]; f = [torch.from_numpy((fr[i].astype(np.float32) + .5) / 255).permute(2, 0, 1) for i in ix]
        for i, d in zip(ix, est.batch(f, n_workers=4)):
            r, s, info = rw.score(d, goal); new[i], ok[i], bd[i] = r, info["cv_ok"], info["box_dist"]
    est.close(); ends = np.cumsum(lens) - 1; out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != "train.npz":
            shutil.copy2(f, out / f.name)
    z["rewards"] = new; np.savez(out / "train.npz", **z)
    rep = dict(frames=N, sam3_missed=int((~ok).sum()), reward_hsv_mean=float(old.mean()), reward_sam3_mean=float(new.mean()), changed_by_more_than_0p2=int((abs(new - old) > .2).sum()), last_frame_in_box=f"{int((bd[ends] <= 1).sum())}/{len(ends)}", last_frame_box_dist=[round(float(v), 2) for v in bd[ends]], first_reward_min=float(min(new[0], *new[ends[:-1] + 1])), worst_reward=float(new.min()))
    (out / "sam3_relabel.json").write_text(json.dumps(dict(rep, src=str(src), demos=str(demos)), indent=1)); print(json.dumps(rep))
