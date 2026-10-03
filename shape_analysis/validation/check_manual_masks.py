"""Synthetic fixtures only; never creates actual human annotations."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from shape_analysis.manual_masks import SCHEMA, rasterize_polygons, encode_rle, decode_rle, validate_export

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent


def run():
    manifest_path=ROOT/'reviews/manual_mask_pilot_20260922/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    cases=[
        {'id':'rectangle','width':8,'height':9,'polygons':[[[1,2],[5,2],[5,7],[1,7]]]},
        {'id':'pixel_center_on_halfopen_edges','width':4,'height':4,'polygons':[[[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]]]},
        {'id':'concave_T','width':24,'height':24,'polygons':[[[0,0],[20,0],[20,5],[12,5],[12,20],[8,20],[8,5],[0,5]]]},
        {'id':'disjoint_components','width':8,'height':8,'polygons':[[[0,0],[2,0],[2,2],[0,2]],[[5,5],[8,5],[8,8],[5,8]]]},
        {'id':'overlap_union','width':8,'height':8,'polygons':[[[0,0],[4,0],[4,4],[0,4]],[[2,2],[6,2],[6,6],[2,6]]]},
        {'id':'slanted_subpixel','width':12,'height':12,'polygons':[[[.25,1.75],[8.2,2.1],[9.5,9.5],[2.4,10.1]]]},
        {'id':'empty','width':4,'height':4,'polygons':[]},
    ]
    for case in cases:
        mask=rasterize_polygons(case['polygons'],case['width'],case['height'])
        case['expected_rle']=encode_rle(mask)
        case['expected_area']=int(mask.sum())
        assert np.array_equal(mask,decode_rle(case['expected_rle'],case['width'],case['height']))
    rectangle=np.zeros((9,8),bool);rectangle[2:7,1:5]=True
    assert np.array_equal(rasterize_polygons(cases[0]['polygons'],8,9),rectangle)
    assert [c['expected_area'] for c in cases[:5]]==[20,1,160,13,28]
    half=np.zeros((4,4),bool);half[0,0]=True
    assert np.array_equal(rasterize_polygons(cases[1]['polygons'],4,4),half)
    (OUT/'manual_masks_geometry_fixtures.json').write_text(json.dumps({'fixture_only':True,'cases':cases},indent=2),encoding='utf-8')
    current=manifest['cases'][0]
    polygons=[[[10,20],[20,20],[20,30],[10,30]]]
    mask=rasterize_polygons(polygons,128,128)
    annotation={k:current[k] for k in ('case_id','source_sha256','image_sha256','rgb_sha256','frame','width','height')}
    annotation.update(polygons=polygons,mask_rle=encode_rle(mask),mask_area_px=100,assessability='assessable',visibility='clear',uncertain=True,note='SYNTHETIC VALIDATION FIXTURE, NOT A HUMAN LABEL',updated_utc='2026-09-22T06:00:00Z')
    bundle={'schema':SCHEMA,'manifest_id':manifest['manifest_id'],'reviewer':'TEST_FIXTURE_NOT_HUMAN','exported_utc':'2026-09-22T06:00:00Z','annotations':[annotation]}
    validated=validate_export(bundle,manifest,artifact_root=manifest_path.parent)
    assert np.array_equal(validated[current['case_id']],mask)
    bad=[]
    def reject(name,change):
        value=deepcopy(bundle);change(value)
        try:validate_export(value,manifest,artifact_root=manifest_path.parent)
        except (ValueError,TypeError):bad.append(name)
        else:raise AssertionError(name+' was accepted')
    reject('foreign_source',lambda b:b['annotations'][0].update(source_sha256='0'*64))
    reject('foreign_image',lambda b:b['annotations'][0].update(image_sha256='0'*64))
    reject('foreign_manifest',lambda b:b.update(manifest_id='0'*64))
    reject('wrong_schema',lambda b:b.update(schema='other'))
    reject('unknown_case',lambda b:b['annotations'][0].update(case_id='unknown'))
    reject('duplicate_case',lambda b:b['annotations'].append(deepcopy(b['annotations'][0])))
    reject('bad_enum',lambda b:b['annotations'][0].update(visibility='normal'))
    reject('empty_reviewer',lambda b:b.update(reviewer=' '))
    reject('missing_timezone',lambda b:b.update(exported_utc='2026-09-22T06:00:00'))
    reject('nan_coordinate',lambda b:b['annotations'][0]['polygons'][0][0].__setitem__(0,float('nan')))
    reject('boolean_coordinate',lambda b:b['annotations'][0]['polygons'][0][0].__setitem__(0,True))
    reject('out_of_bounds',lambda b:b['annotations'][0]['polygons'][0][0].__setitem__(0,-1))
    reject('self_crossing',lambda b:b['annotations'][0].update(polygons=[[[1,1],[7,6],[1,7],[6,1]]]))
    reject('rle_changed',lambda b:b['annotations'][0].update(mask_rle=[16384]))
    reject('rle_negative',lambda b:b['annotations'][0].update(mask_rle=[-1,16385]))
    reject('area_changed',lambda b:b['annotations'][0].update(mask_area_px=99))
    reject('empty_assessable',lambda b:b['annotations'][0].update(polygons=[],mask_rle=[16384],mask_area_px=0))
    reject('unassessable_with_mask',lambda b:b['annotations'][0].update(assessability='unassessable'))
    manifest_rejections=[]
    for name in ('joint_frame_edit','joint_rgb_edit','duplicate_manifest_id','outside_image_path'):
        modified_manifest=deepcopy(manifest);modified_bundle=deepcopy(bundle)
        if name=='joint_frame_edit':
            modified_manifest['cases'][0]['frame']+=1;modified_bundle['annotations'][0]['frame']+=1
        elif name=='joint_rgb_edit':
            modified_manifest['cases'][0]['rgb_sha256']='0'*64;modified_bundle['annotations'][0]['rgb_sha256']='0'*64
        elif name=='duplicate_manifest_id':
            modified_manifest['cases'][1]['case_id']=modified_manifest['cases'][0]['case_id']
        else:
            modified_manifest['cases'][0]['image']='../outside.png'
        try:validate_export(modified_bundle,modified_manifest,artifact_root=manifest_path.parent)
        except ValueError:manifest_rejections.append(name)
        else:raise AssertionError(name+' was accepted')
    empty=deepcopy(bundle);empty['annotations'][0].update(assessability='unassessable',visibility='absent_or_unclear',polygons=[],mask_rle=[16384],mask_area_px=0)
    assert not validate_export(empty,manifest)[current['case_id']].any()
    original=json.loads((ROOT/'reviews/pilot_79_frames_20260922/manifest.json').read_text())
    assert [c['case_id'] for c in manifest['cases']]==[c['case_id'] for c in original['cases'][:12]]
    js_path=OUT/'manual_masks_ui_fixture_export.json'
    js_result=None
    if js_path.exists():
        js=json.loads(js_path.read_text());assert js['reviewer']=='TEST_FIXTURE_NOT_HUMAN'
        js_result=len(validate_export(js,manifest,artifact_root=manifest_path.parent))
    report={'status':'passed','fixture_only':True,'human_annotations_created':0,'geometry_cases':len(cases),'known_area_counts':[c['expected_area'] for c in cases],
        'invalid_cases_rejected':bad,'manifest_mutations_rejected':manifest_rejections,'unassessable_retained':True,'first_12_shuffled_ids_verified':True,'js_export_annotations_validated':js_result,
        'scope':'Python parity/RLE/provenance/validation checks; browser rendering not tested',
        'implementation_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'shape_analysis/manual_masks.py',ROOT/'shape_analysis/manual_mask_template.html',ROOT/'reviews/manual_mask_pilot_20260922/manual_masks.html']}}
    (OUT/'manual_masks_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':run()
