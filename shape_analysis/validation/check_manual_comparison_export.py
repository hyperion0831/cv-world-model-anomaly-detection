"""End-to-end export/import comparison with explicitly synthetic data only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid
import cv2
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shape_analysis.manual_masks import build, rasterize_polygons, encode_rle, SCHEMA
from shape_analysis.compare_manual_masks import run

stamp=datetime.now(timezone.utc).isoformat()
directory=Path(__file__).parent/'synthetic_manual_comparison'/uuid.uuid4().hex[:8]
directory.mkdir(parents=True)
polygons=[[[48,44],[81,44],[81,52],[48,52]],[[60,52],[68,52],[68,77],[60,77]]]
manual=rasterize_polygons(polygons,128,128)
images=np.full((3,128,128,3),180,np.uint8)
images[0][manual]=(166,90,150)
images[1][manual]=(100,100,100)
source=directory/'synthetic_only.hdf5'
with h5py.File(source,'w') as f:
 f.attrs['source_type']='automated_synthetic_test_fixture'
 f.create_dataset('observations/images',data=images)
sha=hashlib.sha256(source.read_bytes()).hexdigest()
cases=[]
for i,image in enumerate(images):
 path=directory/f'synthetic_{i}.png'
 ok,encoded=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR));assert ok
 encoded.tofile(str(path))
 cases.append({'case_id':f'{sha[:20]}:{i}','source_id':sha[:20],'source_sha256':sha,'frame':i,'image':path.name})
source_manifest={'schema':'pusht-human-review-v1','source_type':'automated_synthetic_test_fixture','sources':[{'source_id':sha[:20],'sha256':sha,'source':str(source.resolve())}],'cases':cases}
input_path=directory/'synthetic_source_manifest.json'
input_path.write_text(json.dumps(source_manifest))
artifact=directory/'manual_fixture'
build(input_path,artifact,limit=3)
manifest=json.loads((artifact/'manifest.json').read_text())
rows=[]
for i,case in enumerate(manifest['cases']):
 visible=manual if i<2 else np.zeros((128,128),bool)
 row={key:case[key] for key in ('case_id','source_sha256','frame','image_sha256','rgb_sha256','width','height')}
 row.update(polygons=polygons if i<2 else [],mask_rle=encode_rle(visible),mask_area_px=int(visible.sum()),assessability='assessable' if i<2 else 'unassessable',visibility='clear' if i<2 else 'absent_or_unclear',uncertain=False,note='AUTOMATED SYNTHETIC FIXTURE ONLY, NOT A HUMAN ANNOTATION',updated_utc=stamp)
 rows.append(row)
bundle={'schema':SCHEMA,'manifest_id':manifest['manifest_id'],'reviewer':'AUTOMATED_SYNTHETIC_TEST','exported_utc':stamp,'annotations':rows}
export=directory/'synthetic_export.json';export.write_text(json.dumps(bundle))
template=directory/'synthetic_template.json'
template.write_text(json.dumps({'dimensions':{'width':33,'height':33,'bar_height':8,'stem_width':8},'image_shape':[128,128],'source':'known synthetic fixture only'}))
report=run(artifact/'manifest.json',export,template,directory/'comparison')
summary=json.loads((report.parent/'comparison.json').read_text())
assert summary['annotation_count']==3 and summary['unassessable_count']==1
first,second,third=summary['records']
assert first['automatic_mask_automatic_pose']==first['manual_mask_automatic_pose']==first['manual_mask_refitted_pose']==0
assert second['automatic_mask_automatic_pose'] is None and second['manual_mask_automatic_pose'] is None
assert second['manual_mask_refitted_pose']==0
assert third['comparison_status']=='unassessable' and third['manual_mask_refitted_pose'] is None
assert len(list((report.parent/'figures').glob('*.png')))==2
assert 'NaN' not in (report.parent/'comparison.json').read_text()
try:
 run(artifact/'manifest.json',export,template,report.parent)
 raise AssertionError('Existing output overwritten')
except FileExistsError:pass
result={'checked_utc':datetime.now(timezone.utc).isoformat(),'passed':True,'scope':'Synthetic HDF5 -> image-bound manual manifest -> explicit synthetic export -> validated masks -> full three-condition report. No real frame annotations were generated.','fixture_directory':str(directory.relative_to(ROOT)),'checks':['three cases retained including unassessable','correct zero scores for known exact shape','missing automatic color segmentation remains unavailable','manual mask refit works independently','two figures and strict JSON produced','existing output cannot be overwritten']}
(Path(__file__).parent/'manual_comparison_export_validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
