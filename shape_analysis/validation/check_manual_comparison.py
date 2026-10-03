"""Synthetic-only checks; never writes labels for any recorded image."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shape_analysis.geometry import TTemplate
from shape_analysis.compare_manual_masks import compare_masks

manual=np.zeros((128,128),bool)
manual[44:52,48:81]=True
manual[52:77,60:68]=True
rgb=np.zeros((128,128,3),np.uint8)+180
rgb[manual]=(166,90,150)
template=TTemplate(33,33,8,8)
clean=compare_masks(rgb,manual,template)
assert clean['automatic_segmentation_valid']
assert clean['automatic_mask_iou_with_manual_visible']==1
a=clean['scores']['automatic_mask_automatic_pose']['shape_error']
b=clean['scores']['manual_mask_automatic_pose']['shape_error']
c=clean['scores']['manual_mask_refitted_pose']['shape_error']
assert abs(a-b)<1e-12 and abs(a-c)<1e-12
gray=rgb.copy();gray[manual]=(100,100,100)
missed=compare_masks(gray,manual,template)
assert not missed['automatic_segmentation_valid']
assert missed['scores']['automatic_mask_automatic_pose'] is None
assert missed['scores']['manual_mask_automatic_pose'] is None
assert missed['scores']['manual_mask_refitted_pose'] is not None
assert missed['automatic_mask_iou_with_manual_visible']==0
small=np.zeros_like(manual);small[50,50]=True
tiny=compare_masks(rgb,small,template)
assert tiny['manual_pose'] is None
assert tiny['scores']['manual_mask_refitted_pose'] is None
try:
 compare_masks(rgb,np.zeros((127,128),bool),template)
 raise AssertionError('Wrong resolution accepted')
except ValueError:pass
result={'checked_utc':datetime.now(timezone.utc).isoformat(),'passed':True,'scope':'Purely synthetic masks and colors; no recorded-frame annotations generated','checks':['identical masks give identical three-condition scores','missing automatic segmentation keeps both automatic-pose conditions unavailable','manual mask can independently support fitting despite color-segmentation failure','too-small manual mask gives unavailable pose','wrong mask resolution rejects'],'clean_scores':[a,b,c]}
(Path(__file__).parent/'manual_comparison_validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
