"""CPU runner controls; fixtures check collection behavior, not image quality."""
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('collect_deformation',REPO/'scripts/collect_deformation.py')
runner=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class FakeField:
    def unnormalize(self,value):
        return value*torch.tensor([2.,3.,4.,5.])+torch.tensor([.1,.2,.3,.4])


class FakeWM:
    device='cpu'

    def __init__(self):
        self.m=SimpleNamespace(normalizer={'action':FakeField()})
        self.calls=[]

    def rollout(self,z_hist,a_hist,acts,chunk):
        self.calls.append(dict(history=z_hist.clone(),actions=acts.clone(),noise=torch.rand(1)))
        # Each execution advances by one. Planning endpoints advance by H.
        return z_hist[-1:].expand(len(acts),-1,-1,-1)+acts.shape[1]

    def decode_u8(self,z,chunk):
        values=z[:,0,0,0].to(torch.uint8).cpu().numpy()
        return np.broadcast_to(values[:,None,None,None],(len(z),128,128,3)).copy()


class FakeScorer:
    def __init__(self,valid=True,fail_reward=-10.):
        self.valid=valid
        self.config=SimpleNamespace(fail_reward=fail_reward)

    def measure(self,rgb,mask,score,cross_tile=False):
        return dict(valid=self.valid,residual=.2 if self.valid else None,
                    gain=.2 if self.valid else None,reward=.2 if self.valid else self.config.fail_reward,
                    reasons=[] if self.valid else ['fixture_rejection']),mask.copy()


class FakeSAM:
    def __init__(self,fail_tag=None):
        self.fail_tag=fail_tag

    def predict(self,frames,mode='single',tag=''):
        if self.fail_tag is not None and self.fail_tag in tag:
            raise RuntimeError('fixture SAM failure')
        masks=np.zeros((len(frames),128,128),bool)
        masks[:,40:55,40:55]=True
        return dict(masks=masks,scores=np.full(len(frames),.9,np.float32),
                    cross_tile=np.zeros(len(frames),bool),elapsed_s=0.,diagnostics_json='fixture.json')


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name)
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        # Tests never allocate CUDA, even on a machine where a GPU is visible.
        self.stack.enter_context(patch.object(torch.cuda,'is_available',return_value=False))
        self.stack.enter_context(patch.object(torch.cuda,'synchronize'))
        self.stack.enter_context(patch.object(runner,'write_video'))
        self.config=dict(steps=3,wm_chunk=1,source_hdf5='fixture.hdf5',source_end_frame=12,
                         candidate_gain_threshold=.1,
                         planner=dict(n_sample=3,horizon=3,knots=2,iters=2,
                                      sigma=.1,beta=.7,reward_weight=20.,delta_lim=.1))
        self.z=torch.zeros(10,1,1,1)
        self.anchor=torch.tensor([.12345679,-.2345679,.3456789,-.456789],dtype=torch.float32)
        self.a=self.anchor.expand(10,4).clone()
        self.rgb=np.zeros((128,128,3),np.uint8)
        self.mask=np.zeros((128,128),bool)
        self.mask[40:55,40:55]=True
        self.initial=dict(valid=True,residual=0.,gain=0.,reward=0.,reasons=[])

    def collect(self,mode,wm=None,sam=None,scorer=None,seed=7):
        wm=wm or FakeWM()
        result=runner.collect(wm,sam or FakeSAM(),self.config,self.out,
                              np.zeros((10,128,128,3),np.uint8),self.z,self.a,self.rgb,
                              scorer or FakeScorer(),self.initial,self.mask,self.mask,mode,seed)
        return wm,result,self.out/f'{mode}_s{seed}'

    def test_hold_advances_world_model_and_preserves_exact_actions(self):
        wm,result,path=self.collect('hold')
        self.assertEqual(len(wm.calls),3)
        self.assertEqual(result['n_actions'],3)
        with h5py.File(path/'trajectory.hdf5','r') as f:
            self.assertTrue(f.attrs['complete'])
            np.testing.assert_array_equal(f['observations/images'][:,0,0,0],[0,1,2,3])
            np.testing.assert_array_equal(f['normalized_actions'][:],self.a[:3].numpy())
            np.testing.assert_array_equal(f['actions'][:],FakeField().unnormalize(self.a[:3]).numpy())
            np.testing.assert_array_equal(f['source/context_frame_indices'][:],np.arange(3,13))
            self.assertIn('images[i] -- actions[i]',f.attrs['action_alignment'])

    def test_random_advances_and_exports_actions_that_were_executed(self):
        wm,_,path=self.collect('random')
        self.assertEqual(len(wm.calls),3)
        actual=torch.cat([call['actions'][:,0] for call in wm.calls]).numpy()
        self.assertFalse(np.array_equal(actual,self.a[:3].numpy()))
        with h5py.File(path/'trajectory.hdf5','r') as f:
            np.testing.assert_array_equal(f['normalized_actions'][:],actual)
            np.testing.assert_array_equal(f['observations/images'][:,0,0,0],[0,1,2,3])

    def test_sam_failure_keeps_last_executed_frame_and_action(self):
        with self.assertRaisesRegex(RuntimeError,'fixture SAM failure'):
            self.collect('hold',sam=FakeSAM('exec002'))
        path=self.out/'hold_s7'
        with h5py.File(path/'trajectory.hdf5','r') as f:
            self.assertFalse(f.attrs['complete'])
            self.assertEqual(len(f['normalized_actions']),2)
            np.testing.assert_array_equal(f['observations/images'][:,0,0,0],[0,1,2])
            self.assertFalse(f['sam/masks'][-1].any())
        scores=json.loads((path/'frame_scores.json').read_text())
        self.assertFalse(scores[-1]['valid'])
        self.assertEqual(scores[-1]['reasons'],['execution_feedback_incomplete'])
        self.assertEqual(json.loads((path/'status.json').read_text())['status'],'interrupted')

    def test_candidate_predictions_survive_segmentation_failure(self):
        self.config['steps']=1
        with self.assertRaisesRegex(RuntimeError,'fixture SAM failure'):
            self.collect('guided',sam=FakeSAM('_eval'))
        path=self.out/'guided_s7'
        inputs=list((path/'candidates/inputs').glob('*.npz'))
        self.assertEqual(len(inputs),1)
        with np.load(inputs[0]) as arrays:
            self.assertEqual(arrays['endpoint_rgb'].shape,(3,128,128,3))
            self.assertEqual(arrays['actions'].shape,(3,3,4))
        with h5py.File(path/'trajectory.hdf5','r') as f:
            self.assertFalse(f.attrs['complete'])
            self.assertEqual(len(f['normalized_actions']),0)

    def test_guided_candidates_share_noise_and_execution_matches_hold_noise(self):
        self.config['steps']=1
        guided,_,_=self.collect('guided')
        held,_,_=self.collect('hold')
        # N=3 candidates * 2 iterations, then one executed transition.
        self.assertEqual(len(guided.calls),7)
        for call in guided.calls[:6]:
            torch.testing.assert_close(call['noise'],guided.calls[0]['noise'],rtol=0,atol=0)
        torch.testing.assert_close(guided.calls[-1]['noise'],held.calls[0]['noise'],rtol=0,atol=0)

    def test_seeded_context_restores_cpu_rng(self):
        torch.manual_seed(123)
        before=torch.random.get_rng_state().clone()
        with runner.seeded(torch,9):
            first=torch.rand(4)
        torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)
        with runner.seeded(torch,9):
            second=torch.rand(4)
        torch.testing.assert_close(first,second,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
