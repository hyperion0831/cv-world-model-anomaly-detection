"""Collect SAM-guided MPPI, random-action and hold world-model trajectories.

The original goal-pose runner and received planner are unchanged. Each output
is a new directory; lossless frames, exact actions, SAM feedback and candidates
are retained. A threshold crossing is a candidate for visual review, not a
human label. Run with --config CONFIG.json --out NEW_DIRECTORY.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import cv2
import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def seeded(torch, seed):
    # Encoder/dynamics/decoder may sample on both CPU and CUDA. Restore both
    # streams so planning call count cannot alter executed-state noise.
    cuda_available = torch.cuda.is_available()
    with torch.random.fork_rng(devices=[0] if cuda_available else []):
        torch.manual_seed(seed)
        if cuda_available:
            torch.cuda.manual_seed_all(seed)
        yield


def get_context(path, end):
    from mppi.pose import crop_resize, RES
    with h5py.File(path, 'r') as f:
        ds = f['obs/images/camera_1_color']
        if end < 9 or end >= len(ds):
            raise ValueError('Context end must select ten existing frames')
        return np.stack([crop_resize(np.asarray(ds[i])) for i in range(end-9, end+1)])


def segment_measure(sam, scorer, frames, tag, mode='single'):
    result = sam.predict(frames, mode=mode, tag=tag)
    rows, fitted = [], []
    for rgb, mask, score, cross in zip(frames, result['masks'], result['scores'], result['cross_tile']):
        row, fit = scorer.measure(rgb, mask, float(score), cross_tile=bool(cross))
        rows.append(row)
        fitted.append(fit)
    return rows, result['masks'], np.stack(fitted), result


def write_video(path, frames, fps=10):
    size = (frames.shape[2]*4, frames.shape[1]*4)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        raise RuntimeError('Video writer failed: ' + str(path))
    try:
        for rgb in frames:
            writer.write(cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def collect(wm, sam, config, out, source_rgb, z0, a0, initial_rgb, scorer, initial_row, initial_mask, initial_fit, mode, seed):
    import torch
    from mppi.planner import MPPI
    run = out / f'{mode}_s{seed}'
    run.mkdir(exist_ok=False)
    save_json(run/'status.json', dict(status='running', started_utc=now()))
    params = config['planner']
    z_hist, a_hist = z0.clone(), a0.clone()
    frames, masks, fitted = [initial_rgb.copy()], [initial_mask.copy()], [initial_fit.copy()]
    rows = [dict(step=0, execution_seed=None, **initial_row)]
    normalized, world, plan_records = [], [], []
    planning_step, evaluation_counter = 0, 0
    last_valid_count = 0
    eval_records = []

    def evaluate(acts):
        nonlocal evaluation_counter, last_valid_count
        evaluation_counter += 1
        tag = f'{mode}_s{seed}_t{planning_step:03d}_eval{evaluation_counter:03d}'
        start = time.perf_counter()
        eval_seed = seed * 1000000 + 200000 + planning_step
        # Common random numbers across candidates and optimization iterations:
        # choose actions, rather than the luckiest independently sampled image.
        candidate_rgb=[]
        for candidate in acts:
            with seeded(torch, eval_seed):
                latent = wm.rollout(z_hist, a_hist, candidate[None], 1)
                candidate_rgb.append(wm.decode_u8(latent, 1)[0])
        rgb=np.stack(candidate_rgb)
        torch.cuda.synchronize()
        candidate_dir = run/'candidates'
        candidate_input_dir = candidate_dir/'inputs'
        candidate_input_dir.mkdir(parents=True,exist_ok=True)
        # Retain predictions even if segmentation raises or its worker exits.
        np.savez_compressed(candidate_input_dir/f'{tag}.npz',
                            actions=acts.detach().cpu().numpy(),endpoint_rgb=rgb)
        measured, _, _, response = segment_measure(sam, scorer, rgb, tag, mode='mosaic')
        rewards = np.asarray([r['reward'] for r in measured], dtype=np.float32)
        last_valid_count = sum(r['valid'] for r in measured)
        np.savez_compressed(candidate_dir/f'{tag}.npz', actions=acts.detach().cpu().numpy(), endpoint_rgb=rgb,
                            masks=response['masks'], rewards=rewards)
        record = dict(tag=tag, seed=eval_seed, valid_candidates=last_valid_count, metrics=measured,
                      elapsed_s=time.perf_counter()-start, sam_elapsed_s=response['elapsed_s'],
                      sam_diagnostics=str(response['diagnostics_json']))
        save_json(candidate_dir/f'{tag}.json', record)
        eval_records.append(record)
        return torch.from_numpy(rewards)

    planner = MPPI(evaluate, wm.device, N=params['n_sample'], H=params['horizon'], K=params['knots'],
                   n_iter=params['iters'], sigma=params['sigma'], beta=params['beta'],
                   reward_weight=params['reward_weight'], delta_lim=params['delta_lim'],
                   fail_reward=scorer.config.fail_reward,seed=seed)
    started = time.perf_counter()
    completed = False
    try:
        for step in range(1, config['steps']+1):
            planning_step, evaluation_counter, last_valid_count = step, 0, 0
            anchor = a_hist[-1].clamp(-1,1)
            mean = anchor.expand(params['knots'],-1).clone()
            t0 = time.perf_counter()
            if mode == 'guided':
                plan, _ = planner.plan(anchor, mean)
                action = plan[0] if last_valid_count else anchor.clone()
                decision = 'mppi_first_action' if last_valid_count else 'hold_no_valid_terminal_candidates'
            elif mode == 'random':
                # Same candidate distribution, always take candidate 0, without
                # looking at its SAM reward. Consume all iters to match sampling.
                for _ in range(params['iters']):
                    knots = planner.sample(mean, anchor)
                action = planner.spline(anchor, knots)[0,0]
                decision = 'random_candidate_0'
            elif mode == 'hold':
                action = anchor.clone()
                decision = 'hold_with_world_model_advance'
            else:
                raise ValueError(mode)
            torch.cuda.synchronize()
            plan_s = time.perf_counter()-t0
            execution_seed = seed * 1000000 + 10000 + step
            with seeded(torch, execution_seed):
                z = wm.rollout(z_hist,a_hist,action[None,None],config['wm_chunk'])[0]
                rgb = wm.decode_u8(z[None],config['wm_chunk'])[0]
            z_hist = torch.cat([z_hist[1:],z[None]])
            a_hist = torch.cat([a_hist[1:],action[None]])
            frames.append(rgb)
            normalized.append(action.detach().cpu().numpy())
            world.append(wm.m.normalizer['action'].unnormalize(action).detach().cpu().numpy())
            masks.append(np.zeros(rgb.shape[:2],bool)); fitted.append(np.zeros(rgb.shape[:2],bool))
            rows.append(dict(step=step, execution_seed=execution_seed, valid=False, residual=None,
                             gain=None,reward=float(scorer.config.fail_reward),
                             reasons=['execution_feedback_incomplete']))
            measured, mask, fit, response = segment_measure(sam,scorer,rgb[None],f'{mode}_s{seed}_exec{step:03d}')
            row = dict(step=step, execution_seed=execution_seed, plan_s=plan_s, decision=decision, **measured[0])
            row['negative_candidate'] = bool(row['valid'] and row['gain'] >= config['candidate_gain_threshold'])
            masks[-1]=mask[0]; fitted[-1]=fit[0]; rows[-1]=row
            plan_records.append(dict(step=step, decision=decision, valid_last_iteration=last_valid_count,
                                     evaluations=evaluation_counter, plan_s=plan_s))
            save_json(run/'progress.json',dict(step=step, mode=mode, seed=seed, latest=row))
            print(f'{mode} s{seed} t{step:03d}: residual={row["residual"]} gain={row["gain"]} '
                  f'valid={row["valid"]} reasons={row["reasons"]} plan={plan_s:.2f}s',flush=True)
        completed = True
    finally:
        # Even a failed run retains every actually executed frame and action.
        with h5py.File(run/'trajectory.hdf5','x') as f:
            f.create_dataset('observations/images',data=np.asarray(frames),compression='gzip')
            f.create_dataset('actions',data=np.asarray(world,dtype=np.float32).reshape(-1,4))
            f.create_dataset('normalized_actions',data=np.asarray(normalized,dtype=np.float32).reshape(-1,4))
            f.create_dataset('sam/masks',data=np.asarray(masks),compression='gzip')
            f.create_dataset('sam/aligned_reference',data=np.asarray(fitted),compression='gzip')
            f.create_dataset('source/context_rgb',data=source_rgb,compression='gzip')
            f.create_dataset('source/context_normalized_actions',data=a0.detach().cpu().numpy())
            f.create_dataset('source/context_frame_indices',
                             data=np.arange(config['source_end_frame']-9,config['source_end_frame']+1,dtype=np.int64))
            f.attrs['complete']=completed
            f.attrs['action_alignment']='images[i] -- actions[i] --> images[i+1]'
            f.attrs['source_hdf5']=config['source_hdf5']
            f.attrs['source_end_frame']=config['source_end_frame']
            f.attrs['mode']=mode; f.attrs['seed']=seed
            f.attrs['initial_frame']='world-model reconstruction of last real context frame'
        save_json(run/'frame_scores.json',rows)
        summary=dict(mode=mode,seed=seed,complete=completed,n_actions=len(normalized),n_frames=len(frames),
                     wall_s=time.perf_counter()-started,initial_residual=initial_row['residual'],
                     candidate_frames=[r['step'] for r in rows if r.get('negative_candidate',False)],
                     valid_frames=sum(r['valid'] for r in rows),
                     max_gain=max((r['gain'] for r in rows if r['valid']),default=None),
                     visual_review='pending',plans=plan_records)
        save_json(run/'summary.json',summary)
        write_video(run/'raw.mp4',np.asarray(frames))
        save_json(run/'status.json',dict(status='complete' if completed else 'interrupted',finished_utc=now()))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    params=config['planner']
    if (config['steps']<1 or not config['modes'] or len(set(config['modes']))!=len(config['modes'])
        or any(m not in ('guided','random','hold') for m in config['modes'])
        or not config['seeds'] or len(set(config['seeds']))!=len(config['seeds'])
        or min(config['seeds'])<0 or min(params['n_sample'],params['iters'])<1
        or not 2<=params['knots']<params['horizon'] or config['wm_chunk']!=1
        or not all(np.isfinite(params[k]) and params[k]>0 for k in ('sigma','reward_weight','delta_lim'))
        or not 0<=params['beta']<=1):
        raise ValueError('Invalid protocol; common-noise candidate evaluation requires wm_chunk=1')
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',config)
    save_json(out/'status.json',dict(status='running',started_utc=now(),argv=sys.argv,cwd=str(Path.cwd())))
    try:
        import torch
        from mppi.wm import WM
        from mppi.sam_feedback import SamFeedback
        from mppi.shape_feedback import ShapeFeedback, ShapeFeedbackConfig
        reward_config=ShapeFeedbackConfig(**config.get('reward_config',{}))
        save_json(out/'reward_config.json',asdict(reward_config))
        torch.set_num_threads(config.get('cpu_threads',2))
        source_rgb=get_context(config['source_hdf5'],config['source_end_frame'])
        np.save(out/'source_context.npy',source_rgb)
        wm_config=Path(config['wm_checkpoint']).resolve().parent.parent/'.hydra/config.yaml'
        upstream_commit=subprocess.run(['git','-C',config['upstream_root'],'rev-parse','HEAD'],
                                       capture_output=True,text=True,check=True).stdout.strip()
        upstream_status=subprocess.run(['git','-C',config['upstream_root'],'status','--porcelain'],
                                       capture_output=True,text=True,check=True).stdout
        prov=dict(config_sha256=sha(args.config),source_sha256=sha(config['source_hdf5']),
                  checkpoint_sha256=sha(config['wm_checkpoint']),created_utc=now(),
                  world_model_config_path=str(wm_config),world_model_config_sha256=sha(wm_config),
                  upstream_commit=upstream_commit,upstream_status=upstream_status,
                  context_frame_indices=list(range(config['source_end_frame']-9,config['source_end_frame']+1)),
                  python=sys.version,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                  source_code={str(f.relative_to(REPO)):sha(f) for f in [Path(__file__),*sorted((REPO/'mppi').glob('*.py'))]})
        save_json(out/'provenance.json',prov)
        with SamFeedback(config['sam_python'],config['sam_source'],config['sam_checkpoint'],out/'sam') as sam:
            save_json(out/'sam_provenance.json',sam.ready)
            if sam.ready['source_commit']!=config['expected_sam_commit']:
                raise ValueError('SAM official source commit differs from protocol')
            if sam.ready['checkpoint_sha256']!=config['expected_sam_sha256']:
                raise ValueError('SAM checkpoint hash differs from protocol')
            if sam.ready['source_dirty']:
                raise ValueError('SAM official source has unrecorded modifications')
            ref_result=sam.predict(source_rgb[-1:],'single',tag='reference')
            reference=ref_result['masks'][0]
            np.save(out/'reference_mask.npy',reference)
            scorer=ShapeFeedback(reference,config=reward_config,reference_rgb=source_rgb[-1])
            ref_row,ref_fit=scorer.measure(source_rgb[-1],reference,float(ref_result['scores'][0]),bool(ref_result['cross_tile'][0]))
            save_json(out/'reference_metrics.json',ref_row)
            if not ref_row['valid']:
                raise ValueError('Initial real reference rejected: '+str(ref_row['reasons']))
            with seeded(torch,config['context_seed']):
                wm=WM(config['wm_checkpoint'],'cuda:0',config['upstream_root'])
                z0,a0=wm.window(config['source_hdf5'],config['source_end_frame'])
                initial_rgb=wm.decode_u8(z0[-1:])[0]
            if float(a0.abs().max())>1.1:
                raise ValueError('Context actions outside expected normalization cube')
            init_rows,init_masks,init_fits,_=segment_measure(sam,scorer,initial_rgb[None],'initial_reconstruction')
            if not init_rows[0]['valid']:
                raise ValueError('Initial reconstruction rejected: '+str(init_rows[0]['reasons']))
            baseline=float(init_rows[0]['residual'])
            scorer=ShapeFeedback(reference,baseline_residual=baseline,config=reward_config,reference_rgb=source_rgb[-1])
            initial_row,initial_fit=scorer.measure(initial_rgb,init_masks[0],init_rows[0]['confidence'])
            save_json(out/'initial_metrics.json',dict(baseline_residual=baseline,metrics=initial_row,wm_settings=wm.settings))
            np.save(out/'initial_reconstruction.npy',initial_rgb)
            summaries=[]
            for seed in config['seeds']:
                for mode in config['modes']:
                    summaries.append(collect(wm,sam,config,out,source_rgb,z0,a0,initial_rgb,scorer,initial_row,init_masks[0],initial_fit,mode,seed))
            save_json(out/'summary.json',summaries)
        save_json(out/'status.json',dict(status='complete',finished_utc=now()))
    except BaseException as exc:
        save_json(out/'status.json',dict(status='failed',finished_utc=now(),error=str(exc),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
