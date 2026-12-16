"""build.py (2026-12-07): step 3 of the VLM test set -- cand.json + labels.json -> the test set itself.
  outputs/vlm_testset_20261207/testset/<id>.npz   frames (T,128,128,3) uint8, masks (T,128,16) packed, ens, rigid      testset.json   one entry per clip with its label
  review.html   the clips as looping pictures with their labels, to be checked and corrected in a browser (the button downloads labels_user.json)
labels.json: {"v012": {"label": "intact" | "squeezed" | "unsure", "kind": "..."}}; pick.json: the ids that are in the set. ~/venvs/sam3_est python"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from ood.vlm.sheets import V, crop, un
ZH = {"intact": "完好", "squeezed": "挤压", "unsure": "存疑"}


def main():
    C = {c["id"]: c for c in json.load(open(V / "cand.json"))}; L = json.load(open(V / "labels.json")); ids = json.load(open(V / "pick.json")); T, A = V / "testset", V / "anim"; [d.mkdir(exist_ok=True) for d in (T, A)]; rows, Z, J = [], {}, {}
    for i in ids:
        c = C[i]; f = str(REPO / c["src"]); z = Z.setdefault(f, np.load(f.replace(".json", ".npz"))); e = J.setdefault(f, json.load(open(f))["episodes"])[c["ep"]]; fr, pm = z[f"f{c['ep']}"], z[f"m{c['ep']}"]; m = un(pm)
        np.savez_compressed(T / f"{i}.npz", frames=fr, masks=pm, ens=np.float32(e["ens"]), rigid=np.float32(e["rigid"])); rows.append(dict(c, **L[i]))
        ts = sorted({t for p in c["peaks"] for t in range(max(0, p - 8), min(len(fr), p + 14))}); ims = [Image.fromarray(crop(fr[t], m[t], px=168)) for t in ts]; ims[0].save(A / f"{i}.webp", save_all=True, append_images=ims[1:] + [ims[-1]] * 4, duration=150, loop=0, quality=80)
    (V / "testset.json").write_text(json.dumps(rows, indent=0))
    order = sorted(rows, key=lambda r: ({"unsure": 0, "squeezed": 1, "intact": 2}[r["label"]], r["id"])); js = json.dumps([dict(id=r["id"], label=r["label"], kind=r.get("kind", "")) for r in order], ensure_ascii=False)
    (V / "review.html").write_text("""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>VLM 测试集标签核对</title><style>body{font:15px/1.5 system-ui,sans-serif;margin:16px;background:#f6f6f4;color:#222}
#top{position:sticky;top:0;background:#f6f6f4;padding:8px 0;z-index:1}#g{display:flex;flex-wrap:wrap;gap:10px}.c{background:#fff;border:3px solid #ddd;border-radius:6px;padding:6px;width:180px}.c img{width:168px;height:168px;display:block}
.squeezed{border-color:#c0392b}.intact{border-color:#27864a}.unsure{border-color:#d99a00}.c b{font-weight:600}button{font:inherit;padding:2px 6px;margin:2px 1px;cursor:pointer}.on{background:#222;color:#fff}h2{width:100%;margin:8px 0 0;font-size:17px}</style>
<div id="top"><b>核对标签：</b>只看画面里的 T 有没有变形过（中途变形、后来恢复也算挤压）。改完点 <button onclick="save()">下载 labels_user.json</button> <span id="n"></span></div><div id="g"></div><script>
const R=""" + js + """,ZH=""" + json.dumps(ZH, ensure_ascii=False) + """;const old={};R.forEach(r=>old[r.id]=r.label);let S={};try{S=JSON.parse(localStorage.vlmset||"{}")}catch(e){};R.forEach(r=>{if(S[r.id])r.label=S[r.id]});
const g=document.getElementById('g');let last='';R.forEach(r=>{if(old[r.id]!=last){last=old[r.id];const h=document.createElement('h2');h.textContent=ZH[last]+'（'+R.filter(x=>old[x.id]==last).length+'）';g.append(h)}
const d=document.createElement('div');const draw=()=>{d.className='c '+r.label;d.querySelectorAll('button').forEach(b=>b.className=b.dataset.k==r.label?'on':'')};d.innerHTML='<img loading="lazy" src="anim/'+r.id+'.webp"><b>'+r.id+'</b> '+(r.kind||'')+'<br>';
for(const k in ZH){const b=document.createElement('button');b.textContent=ZH[k];b.dataset.k=k;b.onclick=()=>{r.label=k;S[r.id]=k;localStorage.vlmset=JSON.stringify(S);draw();cnt()};d.append(b)}g.append(d);draw()});
function cnt(){document.getElementById('n').textContent='改了 '+R.filter(r=>r.label!=old[r.id]).length+' 个'}cnt();
function save(){const o={};R.forEach(r=>o[r.id]=r.label);const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o)],{type:'application/json'}));a.download='labels_user.json';a.click()}</script></html>""")
    print(len(rows), "clips", {k: sum(r["label"] == k for r in rows) for k in ZH})


if __name__ == "__main__":
    main()
