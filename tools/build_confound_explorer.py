"""Package actual benchmark cases into a compact, offline interactive comparison."""
from pathlib import Path
import base64
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from shape_analysis.geometry import TTemplate, polygon_vertices


def build():
    source = ROOT / 'experiments/native_shape_benchmark/results_verified'
    manifest = json.loads((source / 'manifest.json').read_text())
    template = TTemplate(**manifest['calibrated_dimensions'])
    archive = np.load(source / 'cases.npz')
    with (source / 'metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
        metrics = {row['id']: row for row in csv.DictReader(handle)}
    data = []
    for i, case_id in enumerate(archive['ids']):
        row = metrics[str(case_id)]
        if row['split'] != 'development' or int(row['pose_index']) >= 4:
            continue
        ok, image = cv2.imencode('.png', cv2.cvtColor(archive['rgb'][i], cv2.COLOR_RGB2BGR))
        assert ok
        contours, _ = cv2.findContours(archive['segmented'][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fmt = lambda points: ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        vertices = polygon_vertices(template, float(row['fit_cx']), float(row['fit_cy']), float(row['fit_angle_deg']))
        data.append({'id': str(case_id), 'pose': int(row['pose_index']), 'group': row['group'], 'cx': float(row['cx']), 'cy': float(row['cy']), 'image': 'data:image/png;base64,' + base64.b64encode(image).decode(), 'contours': [fmt(c.reshape(-1,2)) for c in contours], 'template': fmt(vertices), 'error': float(row['shape_error']), 'tolerant': float(row['tolerant_shape_error'])})
    assert len(data) == 32
    out = ROOT / 'research/20260922_summary'
    out.mkdir(parents=True, exist_ok=True)
    template_text = Path(__file__).with_name('confounds-template.html').read_text(encoding='utf-8')
    assert template_text.count('CONFOUND_CASE_DATA') == 1
    fragment = template_text.replace('CONFOUND_CASE_DATA', json.dumps(data, ensure_ascii=False, separators=(',', ':')))
    assert len(fragment.encode('utf-8')) < 1_000_000
    (out / 't-shape-confounds.html').write_text(fragment, encoding='utf-8')
    style = '''<style>:root{color-scheme:dark;--viz-series-1:#42d6b3;--viz-series-2:#f4c565;--background:#111b29;--foreground:#eaf2fc;--muted-foreground:#aebfd4}body{max-width:960px;margin:32px auto;padding:0 20px;background:var(--background);color:var(--foreground);font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}.viz-controls{display:flex;flex-wrap:wrap;gap:16px;align-items:center}.form-label{display:flex;flex-direction:column;gap:5px}.form-select{font:inherit;padding:8px;border:1px solid #435876;border-radius:5px;background:#22334b;color:var(--foreground);max-width:100%}.form-check{display:flex;align-items:center;gap:8px}.form-check-input{width:18px;height:18px}.text-small{font-size:13px}.text-muted{color:var(--muted-foreground)}.tabular-nums{font-variant-numeric:tabular-nums}a{color:#7ce4d0}[hidden]{display:none!important}</style>'''
    page = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>T 形状实验对照</title>' + style + '</head><body><p><a href="../index.html">返回研究总览</a></p>' + fragment + '<p class="text-small text-muted">数据来自预先生成的四个开发姿态，共32张图。这里切换的是已保存的实验案例；没有重新运行模型或改变参数。选取顺序固定，全部条件均保留。<a href="../../experiments/native_shape_benchmark/README.md">实验定义与完整结果</a></p></body></html>'
    (out / 'confound-explorer.html').write_text(page, encoding='utf-8')
    provenance = {'cases': len(data), 'selection': 'development pose indices 0,1,2,3; all 8 paired conditions', 'image_source': 'saved benchmark RGB bytes; enlarged view adds no image detail', 'metric_source': 'saved fixed-template fits; no new fitting', 'input_sha256': {f: hashlib.sha256((source / f).read_bytes()).hexdigest() for f in ('cases.npz','manifest.json','metrics.csv')}, 'fragment_bytes': len(fragment.encode('utf-8')), 'browser_interaction_verified': False}
    (out / 'confound_explorer_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    build()
