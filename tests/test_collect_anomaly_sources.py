"""CPU subprocess fixtures for a standalone clone's collection orchestration."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

DRAFT=Path(__file__).with_name('portable_collector_draft.py')
if not DRAFT.is_file():
    # The same tests can be copied to repo/tests after the draft is published.
    DRAFT=Path(__file__).resolve().parents[1]/'scripts/collect_anomaly_sources.py'
spec=importlib.util.spec_from_file_location('portable_collector_draft',DRAFT)
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

MOCK_COLLECTOR='''from pathlib import Path
import argparse,json,sys
p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--out');a=p.parse_args()
cfg=json.loads(Path(a.config).read_text()); out=Path(a.out);out.mkdir()
scenario=cfg.get('test_failure_mode','one_reference');end=cfg['source_end_frame']
error=None
if scenario=='unexpected': error='Unexpected mock runtime error'
elif scenario=='all_references': error='Initial real reference rejected: mock bad mask'
elif scenario=='one_reference' and Path(cfg['source_hdf5']).stem=='source_a' and end==9:
 error='Initial reconstruction rejected: mock quality'
status=dict(status='failed',error=error) if error else dict(status='complete')
(out/'status.json').write_text(json.dumps(status))
(out/'received_config.json').write_text(json.dumps(cfg))
print('mock collector',end,cfg['seeds']);print('mock stderr',file=sys.stderr)
sys.exit(1 if error else 0)
'''


def fixture(root, scenario='one_reference', source_count=2):
    repo=root/'arbitrary_clone_name';(repo/'scripts').mkdir(parents=True);(repo/'mppi').mkdir()
    (repo/'scripts/collect_deformation.py').write_text(MOCK_COLLECTOR)
    shutil.copyfile(DRAFT,repo/'scripts/collect_anomaly_sources.py')
    (repo/'mppi/planner.py').write_text('# unchanged planner fixture\n')
    (repo/'mppi/wm.py').write_text('# world model fixture\n')
    rows=[]
    for i in range(source_count):
        cache=root/f'cache{i}.npz';np.savez(cache,valid=np.ones(80,bool))
        rows.append(dict(source_id=f'group_{i}',status='complete',real_cache=str(cache),
                         source_hdf5=str(root/f'source_{chr(97+i)}.hdf5'),split='train'))
    manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(sources=rows)))
    cfg=dict(planner=dict(n_sample=9,horizon=8,knots=3,iters=2,sigma=.35,beta=.7,reward_weight=200.,delta_lim=.25),
             expected_sam_commit='unchanged',sam_checkpoint='absolute-existing-checkpoint',wm_chunk=1,
             context_seed=100,reward_config={},test_failure_mode=scenario)
    base=root/'base.json';base.write_text(json.dumps(cfg))
    return repo,manifest,base,cfg


class TestPortableCollector(unittest.TestCase):
    def run_mock(self,repo,manifest,base,out,project):
        actual_run=subprocess.run
        calls=[]
        def dispatch(argv,*args,**kwargs):
            argv=list(map(str,argv));calls.append(argv)
            if argv==['nvidia-smi']:
                kwargs['stdout'].write('CPU fixture: GPU query mocked\n')
                return subprocess.CompletedProcess(argv,0)
            return actual_run(argv,*args,**kwargs)
        with mock.patch.object(module.subprocess,'run',side_effect=dispatch), redirect_stdout(io.StringIO()):
            module.run_schedule(manifest,base,out,project,repo)
        return calls

    def test_standalone_clone_retry_parameters_and_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repo,manifest,base,original=fixture(root)
            out=root/'runs'/'one'
            calls=self.run_mock(repo,manifest,base,out,repo)
            result=json.loads((out/'manifest.json').read_text())['sources']
            self.assertEqual([a['end'] for a in result[0]['attempts']],[9,29])
            self.assertEqual([a['end'] for a in result[1]['attempts']],[9])
            self.assertEqual([a['exit_status'] for a in result[0]['attempts']],[1,0])
            self.assertEqual(len(list((out/'configs').glob('*.json'))),8)
            for i,row in enumerate(result):
                for attempt in row['attempts']:
                    cfg=json.loads(Path(attempt['config']).read_text())
                    self.assertEqual(cfg['planner'],original['planner'])
                    self.assertEqual(cfg['context_seed'],100)
                    self.assertEqual(cfg['wm_chunk'],1)
                    self.assertEqual(cfg['reward_config'],{})
                    self.assertEqual(cfg['seeds'],[101+i])
                    self.assertEqual(cfg['steps'],25)
                    self.assertEqual(cfg['modes'],['guided','random','hold'])
                    receipt=json.loads((out/'commands'/f"group_{i}_f{attempt['end']}"/'command.json').read_text())
                    self.assertEqual(receipt['cwd'],str(repo.resolve()))
                    self.assertEqual(receipt['command'][1],str((repo/'scripts/collect_deformation.py').resolve()))
                    self.assertEqual(receipt['exit_status'],attempt['exit_status'])
            snapshot=json.loads((out/'source_snapshot/manifest.json').read_text())
            self.assertEqual(snapshot['status'],'complete')
            self.assertEqual(len(snapshot['files']),13) # two scripts, two mppi, plan, eight configs
            for row in snapshot['files']:
                copied=(out/'source_snapshot'/row['snapshot']).read_bytes()
                self.assertEqual(hashlib.sha256(copied).hexdigest(),row['sha256'])
                self.assertEqual(copied,Path(row['source']).read_bytes())
            self.assertEqual(sum(call==['nvidia-smi'] for call in calls),3)
            self.assertFalse((repo/'tools').exists())

    def test_all_rejected_references_preserved_without_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repo,manifest,base,_=fixture(root,'all_references',1)
            out=root/'out'
            self.run_mock(repo,manifest,base,out,repo)
            row=json.loads((out/'manifest.json').read_text())['sources'][0]
            self.assertEqual([a['end'] for a in row['attempts']],[9,29,49,79])
            self.assertEqual(row['generated_runs'],[])
            self.assertTrue(all(a['exit_status']==1 for a in row['attempts']))

    def test_unexpected_error_stops_without_retrying(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repo,manifest,base,_=fixture(root,'unexpected',1)
            out=root/'out'
            with self.assertRaisesRegex(RuntimeError,'Unexpected collector failure'):
                self.run_mock(repo,manifest,base,out,repo)
            receipt=json.loads((out/'group_0_failure.json').read_text())
            self.assertEqual(len(receipt['attempts']),1)
            self.assertEqual(receipt['attempts'][0]['end'],9)
            self.assertFalse((out/'manifest.json').exists())

    def test_command_fallback_captures_real_stdout_stderr_and_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'out';out.mkdir()
            argv=[sys.executable,'-c','import sys;print("actual stdout");print("actual stderr",file=sys.stderr);sys.exit(3)']
            with redirect_stdout(io.StringIO()):
                code=module.record_command(root,out,'fixture',argv,'cpu')
            self.assertEqual(code,3)
            receipt=json.loads((out/'commands/fixture/command.json').read_text())
            self.assertEqual(receipt['command'],argv)
            self.assertEqual(receipt['status'],'failed')
            self.assertEqual(receipt['device'],'cpu')
            self.assertIn('actual stdout',(out/'commands/fixture/stdout.txt').read_text())
            self.assertIn('actual stderr',(out/'commands/fixture/stderr.txt').read_text())

    def test_existing_command_tool_is_preferred(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'tools').mkdir();(root/'tools/run_recorded_command.py').write_text('# fixture')
            with mock.patch.object(module.subprocess,'run',return_value=subprocess.CompletedProcess([],0)) as run:
                self.assertEqual(module.record_command(root,root/'out','x',['child','arg'],'cpu'),0)
            argv=run.call_args.args[0]
            self.assertEqual(argv[:2],[sys.executable,str((root/'tools/run_recorded_command.py').resolve())])
            self.assertEqual(argv[-3:],['--','child','arg'])

    def test_standard_snapshot_uses_dynamic_repository_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repo,_,_,_=fixture(root)
            (root/'tools').mkdir();(root/'tools/snapshot_work_step.py').write_text('# fixture')
            out=root/'a-different-output-location';out.mkdir();(out/'configs').mkdir()
            (out/'plan.json').write_text('{}');(out/'configs/a.json').write_text('{}')
            recorded=[]
            def record(name,argv,device):
                recorded.append((name,list(map(str,argv)),device));return 0
            with mock.patch.object(module,'__file__',str(repo/'scripts/collect_anomaly_sources.py')):
                module.snapshot_sources(root,repo,out,record)
            self.assertEqual(len(recorded),1)
            selected=json.loads((out/'snapshot_spec.json').read_text())['copy']
            self.assertIn('arbitrary_clone_name/scripts/collect_deformation.py',selected)
            self.assertTrue(all('github/cv-world-model-anomaly-detection' not in path for path in selected))
            self.assertEqual(recorded[0][1][-1],str((out/'source_snapshot').resolve()))


if __name__=='__main__':
    unittest.main()
