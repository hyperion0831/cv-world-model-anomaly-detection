"""Freeze a compact inventory and check local handoff links and raw provenance."""
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

import h5py

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    documents = ['START_HERE.md','research/20260922_summary/RESEARCH_REPORT.md','archive/README.md',
                 'PROJECT_CONTEXT_FOR_NEXT_CHAT.md','shape_analysis/README.md','shape_analysis/MANUAL_MASKS.md',
                 'research/index.html','local_runtime/README.md','experiments/stress_rollouts/REVIEW_NOTE_ZH.md']
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.links=[]
        def handle_starttag(self,tag,attrs): self.links += [value for key,value in attrs if key in ('src','href') and value]
    missing, count = [], 0
    for relative in documents:
        path=ROOT/relative
        text=path.read_text(encoding='utf-8-sig')
        if path.suffix=='.html':
            parser=Links();parser.feed(text);links=parser.links
        else:
            links=re.findall(r'\]\(([^)]+)\)',text)
        for link in links:
            link=link.strip('<>')
            if urlsplit(link).scheme or link.startswith('#'):continue
            count+=1
            target=path.parent/unquote(urlsplit(link).path)
            if not target.is_file():missing.append({'document':relative,'link':link})
    assert not missing, missing
    datasets=[]
    for relative in ['experiments/scripted_rollouts/dataset_manifest.json','experiments/long_horizon/dataset_manifest.json','experiments/stress_rollouts/dataset_manifest.json']:
        manifest=json.loads((ROOT/relative).read_text())
        runs=[]
        for run in manifest['runs']:
            assert run['status']=='complete',run['id']
            path=ROOT/run['trajectory']
            actual=digest(path)
            assert actual==run['trajectory_sha256'],run['id']
            with h5py.File(path,'r') as data:
                images=data['observations/images'];actions=data['actions']
                assert images.shape[0]==actions.shape[0]+1
                assert images.shape[1:]==(128,128,3)
                assert bool(data.attrs['complete'])
                frames,steps=images.shape[0],actions.shape[0]
            runs.append({'id':run['id'],'frames':frames,'steps':steps,'trajectory_sha256':actual})
        datasets.append({'manifest':relative,'manifest_sha256':digest(ROOT/relative),'runs':runs})
    human=ROOT/'recordings/20260918T175116_5d9808/trajectory.hdf5'
    assert digest(human)=='a7564969d1ab7a753c413dca8d0b8dc2b7b5801d6b42738b391e9995d4d9eb24'
    git=subprocess.run(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT/'interactive_world_sim',capture_output=True,text=True,check=True).stdout.strip()
    assert not git,git
    full=[]
    for relative in ['analyses/scripted_batch_v2_20260922/batch_summary.json','analyses/stress_batch_v2_20260922/batch_summary.json']:
        path=ROOT/relative
        if path.is_file():
            summary=json.loads(path.read_text());full.append({'summary':relative,'frames':summary['frame_count'],'runs':summary['run_count']})
    queues=[]
    for folder in ['pilot_79_frames_20260922','long_horizon_32_frames_20260922','stress_30_frames_20260922']:
        path=ROOT/'reviews'/folder/'manifest.json'
        value=json.loads(path.read_text())
        queues.append({'manifest':str(path.relative_to(ROOT)),'sha256':digest(path),'cases':len(value['cases'])})
    inventory=[]
    paths=[ROOT/x for x in documents]+list((ROOT/'shape_analysis').glob('*.py'))+list((ROOT/'shape_analysis').glob('*.html'))
    paths += [ROOT/'OPEN_RESEARCH.cmd',ROOT/'tools/build_research_dashboard.py',ROOT/'tools/build_confound_explorer.py',ROOT/'tools/package_review_pilot.py',Path(__file__).resolve()]
    for path in sorted(set(paths)):
        inventory.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':digest(path)})
    result={'checked_utc':datetime.now(timezone.utc).isoformat(),'passed':True,'local_document_links_checked':count,'missing_links':[],
            'new_scripted_runs':sum(len(x['runs']) for x in datasets),'new_scripted_frames':sum(r['frames'] for x in datasets for r in x['runs']),
            'new_scripted_transitions':sum(r['steps'] for x in datasets for r in x['runs']),
            'completed_full_analysis_frames':sum(x['frames'] for x in full),'full_analyses':full,
            'review_cases':sum(q['cases'] for q in queues),'review_queues':queues,'raw_datasets':datasets,
            'original_human_operated_model_recording_unchanged':True,'official_tracked_repository_clean':True,
            'browser_interaction_verified':False,'actual_human_annotations_created_by_agent':0,'inventory':inventory,
            'scope':'Current local link/raw-hash/count/source-code inventory; specialized numerical, image, video and UI-stub checks remain in their separately named validation files.'}
    out=ROOT/'research/validation/delivery_validation.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key:result[key] for key in ['checked_utc','passed','local_document_links_checked','new_scripted_runs','new_scripted_frames','new_scripted_transitions','completed_full_analysis_frames','review_cases','official_tracked_repository_clean','original_human_operated_model_recording_unchanged']},indent=2))


if __name__=='__main__':main()
