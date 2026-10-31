"""CPU audit and feedback recomputation for one completed deformation run."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from mppi.pose import crop_resize
from mppi.shape_feedback import ShapeFeedback, ShapeFeedbackConfig
from dataclasses import asdict


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        return isinstance(b,(int,float)) and bool(np.isclose(a,b,rtol=0,atol=1e-9))
    return a==b


class Audit:
    def __init__(self):
        self.count=0; self.issues=[]; self.skipped=[]

    def check(self,value,name):
        self.count+=1
        if not value:
            self.issues.append(name)

    def guarded(self,name,function):
        try:
            function()
        except Exception as exc:
            self.check(False,f'{name}: {type(exc).__name__}: {exc}')


def validate(root,audit,config_source=None):
    check=audit.check
    cfg,prov=read(root/'config.json'),read(root/'provenance.json')
    check(read(root/'status.json')['status']=='complete','run complete')
    if config_source:
        check(sha(config_source)==prov['config_sha256'],'original config SHA256')
        check(same(read(config_source),cfg),'saved config matches original values')
    else:
        audit.skipped.append('Original config byte hash: supply --config-source to verify')
    check(sha(cfg['source_hdf5'])==prov['source_sha256'],'source HDF5 SHA256')
    check(sha(prov['world_model_config_path'])==prov['world_model_config_sha256'],'world-model Hydra config SHA256')
    sam_prov=read(root/'sam_provenance.json')
    check(sam_prov['source_commit']==cfg['expected_sam_commit'],'SAM source revision')
    check(sam_prov['checkpoint_sha256']==cfg['expected_sam_sha256'],'SAM recorded checkpoint hash')
    check(sam_prov['source_dirty']=='','SAM clean source at execution')
    expected_ids=list(range(cfg['source_end_frame']-9,cfg['source_end_frame']+1))
    check(prov['context_frame_indices']==expected_ids,'provenance context IDs')
    context=np.load(root/'source_context.npy',allow_pickle=False)
    with h5py.File(cfg['source_hdf5'],'r') as source:
        expected_context=np.stack([crop_resize(np.asarray(source['obs/images/camera_1_color'][i])) for i in expected_ids])
    check(np.array_equal(context,expected_context),'stored RGB context matches original source')
    initial=np.load(root/'initial_reconstruction.npy',allow_pickle=False)
    reference=np.load(root/'reference_mask.npy',allow_pickle=False)
    baseline=read(root/'initial_metrics.json')['baseline_residual']
    reward_cfg=read(root/'reward_config.json')
    check(same(reward_cfg,asdict(ShapeFeedbackConfig(**cfg.get('reward_config',{})))),'expanded reward config')
    scorer=ShapeFeedback(reference,baseline_residual=baseline,config=reward_cfg,reference_rgb=context[-1])
    with np.load(root/'sam/reference/result.npz',allow_pickle=False) as ref:
        check(np.array_equal(ref['masks'][0],reference),'frozen reference matches SAM output')
    with np.load(root/'sam/reference/input.npz',allow_pickle=False) as ref_input:
        check(np.array_equal(ref_input['frames'][0],context[-1]),'reference SAM input matches last real frame')
    top_summaries=read(root/'summary.json')
    check(len(top_summaries)==len(cfg['modes'])*len(cfg['seeds']),'run summary count')
    for seed in cfg['seeds']:
        for mode in cfg['modes']:
            name=f'{mode}_s{seed}'; directory=root/name
            def one():
                scores,summary=read(directory/'frame_scores.json'),read(directory/'summary.json')
                check(read(directory/'status.json')['status']=='complete',name+' status')
                check(summary['complete'] and summary['n_actions']==cfg['steps'] and summary['n_frames']==cfg['steps']+1,name+' summary lengths')
                check(summary in top_summaries,name+' top summary identity')
                with h5py.File(directory/'trajectory.hdf5','r') as f:
                    frames,masks,fits=f['observations/images'][:],f['sam/masks'][:],f['sam/aligned_reference'][:]
                    acts,world=f['normalized_actions'][:],f['actions'][:]
                    check(bool(f.attrs['complete']),name+' HDF5 complete')
                    check(f.attrs['mode']==mode and int(f.attrs['seed'])==seed,name+' HDF5 identity')
                    check(f.attrs['action_alignment']=='images[i] -- actions[i] --> images[i+1]',name+' action alignment')
                    check(f.attrs['source_hdf5']==cfg['source_hdf5'] and int(f.attrs['source_end_frame'])==cfg['source_end_frame'],name+' HDF5 source')
                    check(np.array_equal(f['source/context_frame_indices'][:],expected_ids),name+' HDF5 context IDs')
                    check(np.array_equal(f['source/context_rgb'][:],context),name+' HDF5 context pixels')
                count=cfg['steps']+1
                check(frames.shape==(count,128,128,3) and frames.dtype==np.uint8,name+' frames shape/dtype')
                check(masks.shape==fits.shape==(count,128,128) and masks.dtype==fits.dtype==bool,name+' masks shape/dtype')
                check(acts.shape==world.shape==(count-1,4) and acts.dtype==world.dtype==np.float32,name+' actions shape/dtype')
                check(np.isfinite(acts).all() and np.isfinite(world).all() and np.max(np.abs(acts))<=1,name+' finite actions and normalized cube')
                check(np.array_equal(frames[0],initial),name+' common initial image')
                check(len(scores)==count,name+' per-frame score count')
                for step,(rgb,mask,fit,row) in enumerate(zip(frames,masks,fits,scores)):
                    tag='initial_reconstruction' if step==0 else f'{name}_exec{step:03d}'
                    with np.load(root/'sam'/tag/'input.npz',allow_pickle=False) as request:
                        check(np.array_equal(request['frames'][0],rgb),f'{name} frame {step} SAM input')
                    with np.load(root/'sam'/tag/'result.npz',allow_pickle=False) as result:
                        check(np.array_equal(result['masks'][0],mask),f'{name} frame {step} SAM mask')
                        recomputed,aligned=scorer.measure(rgb,mask,float(result['scores'][0]),bool(result['cross_tile'][0]))
                    check(row['step']==step,f'{name} frame {step} index')
                    check(same(recomputed,{k:row.get(k) for k in recomputed}),f'{name} frame {step} all feedback metrics')
                    check(np.array_equal(aligned,fit),f'{name} frame {step} aligned reference')
                    if step:
                        check(row['execution_seed']==seed*1000000+10000+step,f'{name} frame {step} execution seed')
                        check(row['negative_candidate']==bool(row['valid'] and row['gain']>=cfg['candidate_gain_threshold']),f'{name} frame {step} candidate flag')
                check(summary['valid_frames']==sum(r['valid'] for r in scores),name+' valid-frame count')
                check(summary['candidate_frames']==[r['step'] for r in scores if r.get('negative_candidate',False)],name+' candidate-frame list')
                check(same(summary['max_gain'],max((r['gain'] for r in scores if r['valid']),default=None)),name+' max gain')
                check(same(summary['initial_residual'],baseline),name+' initial residual')
                check(len(summary['plans'])==cfg['steps'],name+' plan count')
                expected=cfg['steps']*cfg['planner']['iters'] if mode=='guided' else 0
                check(len(list((directory/'candidates').glob('*.npz')))==expected,name+' candidate batch count')
                for step in range(1,cfg['steps']+1) if mode=='guided' else []:
                    for iteration in range(1,cfg['planner']['iters']+1):
                        tag=f'{name}_t{step:03d}_eval{iteration:03d}'; label=f'{name} candidates {step}/{iteration}'
                        record=read(directory/'candidates'/f'{tag}.json')
                        with np.load(directory/'candidates'/f'{tag}.npz',allow_pickle=False) as a, np.load(directory/'candidates/inputs'/f'{tag}.npz',allow_pickle=False) as raw, np.load(root/'sam'/tag/'result.npz',allow_pickle=False) as sam:
                            n,h=cfg['planner']['n_sample'],cfg['planner']['horizon']
                            check(a['actions'].shape==(n,h,4) and a['endpoint_rgb'].shape==(n,128,128,3),label+' shapes')
                            check(a['actions'].dtype==np.float32 and a['endpoint_rgb'].dtype==np.uint8 and a['rewards'].dtype==np.float32,label+' dtypes')
                            check(np.isfinite(a['actions']).all() and np.max(np.abs(a['actions']))<=1,label+' action range')
                            check(np.array_equal(a['actions'],raw['actions']) and np.array_equal(a['endpoint_rgb'],raw['endpoint_rgb']),label+' pre-SAM archive')
                            check(np.array_equal(a['masks'],sam['masks']),label+' SAM masks')
                            check(len(record['metrics'])==n and np.array_equal(a['rewards'],np.asarray([r['reward'] for r in record['metrics']],np.float32)),label+' rewards')
                            check(record['valid_candidates']==sum(r['valid'] for r in record['metrics']),label+' valid count')
                            check(record['seed']==seed*1000000+200000+step,label+' common-noise seed')
                        if iteration==cfg['planner']['iters']:
                            check(summary['plans'][step-1]['valid_last_iteration']==record['valid_candidates'],label+' plan valid-count match')
            audit.guarded(name,one)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--config-source',type=Path)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    audit=Audit()
    audit.guarded('root',lambda:validate(args.run.resolve(),audit,args.config_source))
    result=dict(status='passed' if not audit.issues else 'failed',checks=audit.count,issues=audit.issues,
                skipped=audit.skipped,run=str(args.run.resolve()),device='cpu',checked_utc=datetime.now(timezone.utc).isoformat())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False))
    return int(bool(audit.issues))


if __name__=='__main__':
    raise SystemExit(main())
