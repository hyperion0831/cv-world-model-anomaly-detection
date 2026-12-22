"""full detector (AREA, CONN, DRIFT; detect_npz.py, unchanged) on the 40 steps after each success fire: arms held still (redream) against the policy acting on (the original rollout)."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0,"/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216/code"); sys.argv=["x"]
import detect_npz as D
R=Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216"); EV=Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval"); O=Path("/tmp/claude-1000/s/552428422719/scratchpad/hold")
src={"noebm_s43_step_20000_s0":EV/"yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346/step_20000_s0.npz","noebm_s44_step_2000_s0":next(EV.glob("*noebm_s44*"))/"step_2000_s0.npz","bc_base_s0":EV/"bc_base_s0.npz"}
j=D.J.Judge(); out={}
for n,p in src.items():
    H=np.load(R/f"res/redream/{n}_seed0_hold40.npz"); F=np.load(p)["frames"]; rows=[]
    for k,(e,f) in enumerate(zip(H["ep"],H["fire"])):
        e,f=int(e),int(f); r=dict(ep=e,fire=f)
        for tag,X in (("held",H["frames"][k]),("acting",F[e])):
            X=X[:f+41]; s=D.signals(j.measure(X)); fs={q:D.first(s[q],D.THR[q]) for q in D.NAMES}; h=[v for v in fs.values() if v>=0]; r[tag]=dict(len=len(X),which=fs,first=min(h) if h else -1)
        rows.append(r)
    out[n]=rows; json.dump(out,open(O/"hold_full.json","w"))
    ok=[r for r in rows if r["fire"]+40<200]; pre=lambda r:0<=r["acting"]["first"]<=r["fire"] or 0<=r["held"]["first"]<=r["fire"]
    print(n,"fires",len(ok),"alarm already before",sum(pre(r) for r in ok),"| alarm within 40 steps, clean fires: acting",sum(r["acting"]["first"]>r["fire"] for r in ok if not pre(r)),"held",sum(r["held"]["first"]>r["fire"] for r in ok if not pre(r)),flush=True)
print("done")
