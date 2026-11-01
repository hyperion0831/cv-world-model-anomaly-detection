"""Run predeclared multi-episode collection, preserving failures and commands.

Runs from a standalone repository clone. A project containing the standard
recording/snapshot tools can still use them; otherwise local equivalents save
the same command evidence and a checked pre-run source snapshot in this run.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record_command(project, output, name, argv, device='cuda'):
    """Prefer project recording tools; clone fallback records the actual child."""
    project, output = Path(project).resolve(), Path(output).resolve()
    argv = list(map(str, argv))
    folder = output / 'commands' / name
    standard = project / 'tools/run_recorded_command.py'
    if standard.is_file():
        command = [sys.executable, str(standard), '--record', str(folder),
                   '--cwd', str(project), '--device', device, '--', *argv]
        return subprocess.run(command, cwd=project).returncode
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(command=argv, cwd=str(project), device=device,
                  started_utc=now(), status='running', recorder='standalone-fallback-v1')
    path = folder / 'command.json'
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    start = time.perf_counter()
    with (folder/'stdout.txt').open('w',encoding='utf-8') as stdout, (folder/'stderr.txt').open('w',encoding='utf-8') as stderr:
        try:
            result = subprocess.run(argv, cwd=project, env=env, stdout=stdout, stderr=stderr)
            code = result.returncode
        except BaseException as exc:
            record.update(status='interrupted_or_failed', error_type=type(exc).__name__, finished_utc=now())
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            raise
    record.update(exit_status=code, status='completed' if code==0 else 'failed',
                  finished_utc=now(), wall_seconds=time.perf_counter()-start)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record),flush=True)
    for filename in ('stdout.txt','stderr.txt'):
        print(filename+':\n'+(folder/filename).read_text(encoding='utf-8')[-3500:],flush=True)
    return code


def snapshot_sources(project, repo, output, record):
    """Save actual executable source and every already-materialized config."""
    project, repo, output = map(lambda p: Path(p).resolve(), (project,repo,output))
    selected = [(Path(__file__).resolve(),'repo/scripts/collect_anomaly_sources.py'),
                (repo/'scripts/collect_deformation.py','repo/scripts/collect_deformation.py'),
                (output/'plan.json','run/plan.json')]
    selected += [(path,'repo/mppi/'+path.name) for path in sorted((repo/'mppi').glob('*.py'))]
    selected += [(path,'run/configs/'+path.name) for path in sorted((output/'configs').glob('*.json'))]
    if not all(path.is_file() for path,_ in selected):
        raise FileNotFoundError('Missing source/config required by the pre-run snapshot')
    destination = output / 'source_snapshot'
    standard = project / 'tools/snapshot_work_step.py'
    relative = []
    can_use_standard = standard.is_file()
    for path,_ in selected:
        try:
            relative.append(path.relative_to(project).as_posix())
        except ValueError:
            can_use_standard = False
    try:
        destination.relative_to(project)
    except ValueError:
        can_use_standard = False
    if can_use_standard:
        spec = output/'snapshot_spec.json'
        save(spec,dict(record_kind='before-multisource-rollouts',
             note='Complete fixed attempt schedule and actual source before first rollout; paths relative to supplied project root',
             copy=sorted(set(relative))))
        if record('snapshot',[sys.executable,standard,'create','--spec',spec,'--output',destination],'cpu'):
            raise RuntimeError('Snapshot failed')
        return
    destination.mkdir(exist_ok=False)
    entries = []
    for path, relative_path in selected:
        fingerprint = digest(path)
        target = destination/'files'/relative_path
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        if digest(target)!=fingerprint:
            raise RuntimeError('Source changed while snapshotting: '+str(path))
        entries.append(dict(source=str(path),snapshot=target.relative_to(destination).as_posix(),
                            size_bytes=path.stat().st_size,sha256=fingerprint,mode='copy'))
    save(destination/'manifest.json',dict(schema='standalone-source-snapshot-v1',status='complete',
         created_utc=now(),record_kind='before-multisource-rollouts',
         note='Actual source and all fixed configurations copied and hash-checked before first rollout',
         project_cwd=str(project),repository=str(repo),files=entries))
    save(output/'snapshot_receipt.json',dict(status='complete',backend='standalone-fallback-v1',
         manifest=str(destination/'manifest.json'),manifest_sha256=digest(destination/'manifest.json'),
         file_count=len(entries),checked_utc=now()))


def run_schedule(manifest_path, base_config_path, output, project, repo):
    project, repo, output = map(lambda p: Path(p).resolve(),(project,repo,output))
    output.mkdir(parents=True,exist_ok=False)
    sources=json.loads(Path(manifest_path).read_text(encoding='utf-8'))['sources']
    base=json.loads(Path(base_config_path).read_text(encoding='utf-8-sig'))
    (output/'configs').mkdir(); (output/'commands').mkdir()
    jobs=[]
    # This is the original fixed scheduling/parameter logic. Snapshot/recording
    # portability does not change sources, seeds, actions, retry order or reward.
    for index,source in enumerate(sources):
        if source['status']!='complete':
            jobs.append(dict(source_id=source['source_id'],status='no_valid_reference',source=source))
            continue
        with np.load(source['real_cache'],allow_pickle=False) as cache:
            real_valid=cache['valid']
        options=[]
        for end in (9,29,49,79):
            if end>=len(real_valid) or not real_valid[end]: continue
            cfg=copy.deepcopy(base)
            cfg.update(source_hdf5=source['source_hdf5'],source_end_frame=end,
                       steps=25,seeds=[101+index],modes=['guided','random','hold'])
            path=output/'configs'/f"{source['source_id']}_f{end}.json"
            save(path,cfg)
            options.append(dict(config=str(path),end=end,run=str(output/f"{source['source_id']}_f{end}")))
        jobs.append(dict(source=source,source_id=source['source_id'],status='planned',options=options))
    save(output/'plan.json',dict(created_utc=now(),jobs=jobs,
         retry_rule='Only rejected initial real reference or initial reconstruction; fixed end9,29,49,79 order; no outcome-based retries'))
    def record(name,argv,device='cuda'):
        return record_command(project,output,name,argv,device)
    snapshot_sources(project,repo,output,record)
    results=[]
    for job in jobs:
        attempts=[]; successful=None
        for option in job.get('options',[]):
            name=f"{job['source_id']}_f{option['end']}"
            record('gpu_'+name,['nvidia-smi'],'none')
            code=record(name,[sys.executable,repo/'scripts/collect_deformation.py',
                              '--config',option['config'],'--out',option['run']])
            status_path=Path(option['run'])/'status.json'
            status=json.loads(status_path.read_text()) if status_path.exists() else {}
            attempts.append(dict(**option,exit_status=code,status=status))
            if code==0:
                successful=option['run']; break
            error=status.get('error','')
            if not error.startswith(('Initial real reference rejected:','Initial reconstruction rejected:')):
                save(output/f"{job['source_id']}_failure.json",dict(attempts=attempts))
                raise RuntimeError(f'Unexpected collector failure: {name}: {error}')
        result=dict(**job['source'],generated_runs=[] if successful is None else [successful],attempts=attempts)
        save(output/f"{job['source_id']}_result.json",result)
        results.append(result)
        print(json.dumps(dict(source=job['source_id'],success=successful,attempts=len(attempts))),flush=True)
    save(output/'manifest.json',dict(sources=results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--base-config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--project-root',type=Path,help='Optional working directory; defaults to this repository')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    project=repo if args.project_root is None else args.project_root.resolve()
    run_schedule(args.manifest,args.base_config,args.out,project,repo)


if __name__=='__main__':
    main()
