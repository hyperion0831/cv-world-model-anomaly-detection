"""fig_roc.py (2026-12-21, v2): ROC of the energy gap and of our checks at the moment of the squeeze, on the same lambda-0 dreams, one value per 4-step chunk: positives = chunks that start within 8 steps of the squeeze
onset (38 dreams, comfort-zone labels), negatives = all chunks of the 50 dreams the same rule labels call unsqueezed.  That is conservative for our checks: at least 3 of
the 50 are broken (both blind labellers).  The blind labels are NOT used as truth for "intact": they call 11 of 12 rule-squeezed controls intact (cz_blind.py).  Chunk scores instead of episode
maxima: unsqueezed dreams run longer before their first success, and a maximum over more chunks is higher for any signal.  Diamond = our alarm line from real data.  Interval: bootstrap over dreams.  -> fig/roc.{pdf,png}"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cz_compare import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = json.load(open(O / "res/cz_label/blind.json")); L0 = [r for r in R if r["method"] == "rl_noE"]; P, N, Na = [r for r in L0 if r["squeezed"]], [r for r in L0 if not r["squeezed"]], [r for r in L0 if not r["squeezed"] and B[r["id"]] != "broken"]
ch = lambda r, k: np.array([r["gap"][i] if k == "energy" else r["o"][c:c + 4].max() for i, c in enumerate(r["chunks"])]); near = lambda r, k: ch(r, k)[np.abs(r["chunks"] - r["t_first"]) <= 8]; rng = np.random.default_rng(0); out = dict(n_pos=len(P), n_neg=len(N))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
fig, a = plt.subplots(figsize=(1.75, 1.75)); fig.subplots_adjust(left=.2, right=.97, top=.97, bottom=.18); a.plot([0, 1], [0, 1], color="#b0b0b0", lw=.7, ls=(0, (3, 2)))
for k, c, n, p in (("ours", "#2f6db5", "our checks", (.17, .77)), ("energy", "#4f9d5d", "ASM energy gap", (.50, .15))):
    pp, nn = [near(r, k) for r in P], [ch(r, k) for r in N]; x, y = np.concatenate(pp), np.concatenate(nn); u = np.r_[np.inf, np.sort(np.unique(np.r_[x, y]))[::-1]]; a.plot([(y >= v).mean() for v in u], [(x >= v).mean() for v in u], color=c, lw=1.5)
    bs = [auroc(np.concatenate([pp[i] for i in rng.integers(len(pp), size=len(pp))]), np.concatenate([nn[i] for i in rng.integers(len(nn), size=len(nn))])) for _ in range(300)]; out[k] = [auroc(x, y), *np.percentile(bs, [2.5, 97.5]), auroc(x, np.concatenate([ch(r, k) for r in Na]))]
    a.text(*p, f"{n}\nAUROC {out[k][0]:.2f}", fontsize=6.4, color="#333333", va="center"); print(k, "AUROC %.3f [%.3f, %.3f] | without the 3 dreams both blind labellers call broken %.3f" % tuple(out[k]), len(x), len(y))
    if k == "ours": out["point"] = [float((y > 1).mean()), float((x > 1).mean())]; a.plot(*[[v] for v in out["point"]], "D", ms=4.2, color=c, mec="white", mew=.6, zorder=5); print("operating point: chunks", out["point"], "| dreams alarmed: broken", sum(r["ours"] > 1 for r in P), "/", len(P), "unsqueezed", sum(r["ours"] > 1 for r in N), "/", len(N))
a.set_xlim(-.02, 1.02); a.set_ylim(-.02, 1.02); a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1]); a.set_xlabel("unsqueezed chunks flagged", labelpad=1.5); a.set_ylabel("chunks at the squeeze flagged", labelpad=1); a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, pad=1.5)
json.dump(out, open(O / "res/roc.json", "w"), indent=1)
for x in ("pdf", "png"): fig.savefig(O / f"fig/roc.{x}", dpi=400)
