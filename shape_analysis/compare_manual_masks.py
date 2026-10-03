"""Compare automatic and independently supplied visible masks with one fixed T.

No annotation is generated here. The three residuals are diagnostic conditions,
not an additive causal decomposition or a physical-deformation classification.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .geometry import TTemplate, fit_pose
from .manual_masks import validate_export
from .metrics_v2 import measure_shape
from .segmentation import segment_t


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_masks(rgb, manual_mask, template):
    """Three diagnostic conditions; caller establishes annotation provenance."""
    manual_mask = np.asarray(manual_mask, dtype=bool)
    if manual_mask.shape != rgb.shape[:2]:
        raise ValueError('Manual mask resolution differs from RGB')
    segmentation = segment_t(rgb)
    automatic = segmentation['mask']
    auto_pose = fit_pose(automatic, template) if segmentation['valid'] else None
    manual_pose = fit_pose(manual_mask, template) if manual_mask.sum() >= 8 else None
    scores = {}
    for name, observed, pose in (
        ('automatic_mask_automatic_pose', automatic, auto_pose),
        ('manual_mask_automatic_pose', manual_mask, auto_pose),
        ('manual_mask_refitted_pose', manual_mask, manual_pose),
    ):
        scores[name] = measure_shape(observed, pose['mask'], normalization_length_px=max(template.width, template.height)) if pose is not None and observed.any() else None
    union = (automatic | manual_mask).sum()
    return {'scores': scores, 'automatic_segmentation_valid': bool(segmentation['valid']),
            'automatic_mask_iou_with_manual_visible': float((automatic & manual_mask).sum() / union) if union else None,
            'automatic_area_px': int(automatic.sum()), 'manual_visible_area_px': int(manual_mask.sum()),
            'automatic_flags': segmentation['flags'],
            'automatic_mask': automatic, 'automatic_pose': auto_pose, 'manual_pose': manual_pose}


def comparison_figure(rgb, manual, result, output, title):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    for ax, key, mask, pose, label in zip(axes,
        ('automatic_mask_automatic_pose', 'manual_mask_automatic_pose', 'manual_mask_refitted_pose'),
        (result['automatic_mask'], manual, manual),
        (result['automatic_pose'], result['automatic_pose'], result['manual_pose']),
        ('Automatic mask / automatic pose', 'Manual visible mask / automatic pose', 'Manual visible mask / refitted pose')):
        ax.imshow(rgb, interpolation='nearest')
        if mask.any(): ax.contour(mask, levels=[.5], colors=['#28bd91'], linewidths=1)
        if pose is not None: ax.contour(pose['mask'], levels=[.5], colors=['#f8c15a'], linewidths=1, linestyles='dashed')
        score = result['scores'][key]
        value = f"{score['shape_error']:.4f}" if score else 'unavailable'
        ax.set_title(label + '\n1-IoU: ' + value, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title + '\nSolid green: supplied mask; dashed yellow: fixed-size template', fontsize=10)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def run(manifest_path, annotation_path, template_path, output):
    manifest_path, annotation_path, template_path, output = map(Path, (manifest_path, annotation_path, template_path, output))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    bundle = json.loads(annotation_path.read_text(encoding='utf-8-sig'))
    masks = validate_export(bundle, manifest, artifact_root=manifest_path.parent)
    if not masks:
        raise ValueError('No supplied annotations. Draw and export visible masks first.')
    specification = json.loads(template_path.read_text(encoding='utf-8-sig'))
    template = TTemplate(**specification['dimensions'])
    cases = {case['case_id']: case for case in manifest['cases']}
    annotations = {row['case_id']: row for row in bundle['annotations']}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'figures').mkdir()
    records, links = [], []
    for index, (case_id, manual) in enumerate(masks.items()):
        annotation, case = annotations[case_id], cases[case_id]
        row = {'case_id': case_id, 'frame': case['frame'], 'reviewer': bundle['reviewer'],
               'source_sha256': case['source_sha256'], 'assessability': annotation['assessability'],
               'visibility': annotation['visibility'], 'uncertain': annotation['uncertain'],
               'manual_note': annotation['note'], 'manual_updated_utc': annotation['updated_utc']}
        row['eligible_for_unoccluded_geometry_review'] = annotation['assessability'] == 'assessable' and annotation['visibility'] == 'clear' and not annotation['uncertain']
        row['comparison_status'] = 'unassessable' if annotation['assessability'] == 'unassessable' else 'available'
        if annotation['assessability'] == 'unassessable':
            row.update(automatic_mask_automatic_pose=None, manual_mask_automatic_pose=None, manual_mask_refitted_pose=None)
            row['reason'] = 'Explicitly unassessable annotation, not a normal/negative label.'
            records.append(row)
            continue
        image_path = (manifest_path.parent / case['image']).resolve()
        if not image_path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError('Image path escapes the annotation artifact')
        rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if list(rgb.shape[:2]) != specification['image_shape']:
            raise ValueError('Fixed template resolution differs from annotation image')
        if hashlib.sha256(rgb.tobytes()).hexdigest() != case['rgb_sha256']:
            raise ValueError('Decoded RGB hash differs from the annotated image')
        result = compare_masks(rgb, manual, template)
        row.update({key: (value['shape_error'] if value else None) for key, value in result['scores'].items()})
        for key in ('automatic_segmentation_valid','automatic_mask_iou_with_manual_visible','automatic_area_px','manual_visible_area_px','automatic_flags'):
            row[key] = result[key]
        row['supplementary_measurements'] = result['scores']
        if result['manual_pose'] is None:
            row['comparison_status'] = 'insufficient_manual_pixels_for_pose'
            row['eligible_for_unoccluded_geometry_review'] = False
        figure = f'figures/case_{index+1:03d}.png'
        comparison_figure(rgb, manual, result, output / figure, f'Frame {case["frame"]} | visibility={annotation["visibility"]} | uncertain={annotation["uncertain"]}')
        row['figure'] = figure
        links.append((case_id, figure))
        records.append(row)
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'reviewer': bundle['reviewer'],
               'annotation_count': len(records), 'unassessable_count': sum(x['comparison_status']=='unassessable' for x in records),
               'geometry_review_eligible_count': sum(x['eligible_for_unoccluded_geometry_review'] for x in records),
               'manifest_sha256': digest(manifest_path), 'annotation_sha256': digest(annotation_path),
               'template_sha256': digest(template_path), 'fixed_template': specification,
               'source_code_sha256': {name: digest(Path(__file__).parent/name) for name in ('compare_manual_masks.py','manual_masks.py','geometry.py','segmentation.py','metrics_v2.py')},
               'interpretation': 'Three diagnostic conditions, not additive causal attribution. A manual visible mask is not a full unoccluded-object mask or physical-shape ground truth. No anomaly labels are generated.',
               'records': records}
    (output / 'comparison.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    columns = ['case_id','frame','reviewer','assessability','visibility','uncertain','comparison_status','eligible_for_unoccluded_geometry_review','automatic_mask_automatic_pose','manual_mask_automatic_pose','manual_mask_refitted_pose','automatic_mask_iou_with_manual_visible','automatic_area_px','manual_visible_area_px']
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns);writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in records)
    pictures = ''.join(f'<h2>{html.escape(case_id)}</h2><img src="{path}" alt="Three mask and pose conditions">' for case_id,path in links)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>人工可见轮廓诊断</title><style>body{{max-width:1200px;margin:30px auto;padding:20px;font:16px/1.7 system-ui}}img{{width:100%}}h2{{font-size:18px}}</style><h1>同一尺寸模板下，比较分割与位姿的影响</h1><p>共{len(records)}条已提交标注，{summary['unassessable_count']}条明确不可判定。依次比较：自动轮廓/自动位姿、人工可见轮廓/原自动位姿、人工可见轮廓/重新拟合位姿。</p><p>三者差值不是可加和的因果分解。遮挡区域没有被补全，人工轮廓也不是完整物体的物理真值。只有可见性、边界不确定性等条件允许时，残差才适合用于讨论形状。</p><p><a href="comparison.csv">CSV</a> · <a href="comparison.json">来源、标签与全部诊断</a></p>{pictures}</html>'''
    (output / 'report.html').write_text(page, encoding='utf-8')
    return output / 'report.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.manifest,args.annotations,args.template,args.output))


if __name__ == '__main__':
    main()
