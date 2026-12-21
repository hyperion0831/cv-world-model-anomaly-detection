"""cz_blind.py (2026-12-21): the two blind label sets (Sonnet labellers P1, P2; cz_sheets.py) joined -> res/cz_label/blind.json {dream id: broken | intact | disputed}; prints agreement, the controls, and
our alarms / the energy against the blind labels.  broken / intact = both labellers say so."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cz_compare import *
L = O / "res/cz_label"; K = json.load(open(L / "key.json")); A, B = (json.load(open(L / f"{p}/labels.json")) for p in ("P1", "P2")); assert set(A) == set(B) == set(K)
c = {i: (A[i]["label"] if A[i]["label"] == B[i]["label"] and A[i]["label"] != "unsure" else "disputed") for i in K}; json.dump({K[i]["id"]: c[i] for i in K}, open(L / "blind.json", "w"), indent=1); Rd = {r["id"]: r for r in R}
from collections import Counter
print("P1", Counter(v["label"] for v in A.values()), "P2", Counter(v["label"] for v in B.values()), "| same label", sum(A[i]["label"] == B[i]["label"] for i in K), "/", len(K))
two = [i for i in K if A[i]["label"] != "unsure" and B[i]["label"] != "unsure"]; po = np.mean([A[i]["label"] == B[i]["label"] for i in two]); a, b = (np.mean([X[i]["label"] == "broken" for i in two]) for X in (A, B)); pe = a * b + (1 - a) * (1 - b); print(f"Cohen kappa {(po - pe) / (1 - pe):.2f} on {len(two)}")
print("controls (rule label squeezed):", Counter(c[i] for i in K if K[i]["control"]))
for lab in ("broken", "disputed", "intact"): x = [i for i in K if not K[i]["control"] and c[i] == lab]; print(f"rule label unsqueezed, blind {lab}: {len(x)}, our alarm {sum(Rd[K[i]['id']]['ours'] > 1 for i in x)}", [(K[i]["id"], Rd[K[i]["id"]]["alarm"], A[i]["label"][0] + (A[i]["kind"] or "-")[:3], A[i]["step"], B[i]["label"][0] + (B[i]["kind"] or "-")[:3], B[i]["step"]) for i in x if lab != "intact" or Rd[K[i]["id"]]["ours"] > 1])
