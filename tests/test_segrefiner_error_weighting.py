from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F

from test_segrefiner_dual_edge import fixture
from test_segrefiner_synthetic_search import TinyRefiner
from parcel_hrnet.engine import save_json,digest


class ErrorWeightTests(unittest.TestCase):
    def test_weighted_bce_is_normalized_and_edge_unchanged(self):
        from parcel_segrefiner.delineation_losses import OriginalErrorBCEEdgeLoss,masked_edge_loss
        z=torch.tensor([[[[1.,-2.,.5],[0.,3.,-1.],[2.,.5,-.5]]]],requires_grad=True)
        y=torch.tensor([[[[1,1,0],[0,1,0],[1,0,1]]]],dtype=torch.bool)
        coarse=y.clone();coarse[0,0,0,1]=False;coarse[0,0,1,0]=True
        valid=torch.ones_like(y);valid[0,0,2,2]=False
        loss=OriginalErrorBCEEdgeLoss(3.)
        value,parts=loss(z,y,valid,coarse)
        weight=torch.where(coarse!=y,3.,1.)*valid
        expected=(F.binary_cross_entropy_with_logits(z,y.float(),reduction='none')*weight).sum()/weight.sum()
        edge=masked_edge_loss(z,y,valid)
        torch.testing.assert_close(value,expected+edge)
        self.assertAlmostEqual(parts['bce'],float(expected),places=6)
        self.assertAlmostEqual(parts['original_error_fraction'],2/8,places=6)
        value.backward();self.assertEqual(float(z.grad[0,0,2,2]),0.)
        with self.assertRaises(ValueError):loss(z,y,valid)

    def test_unit_weight_matches_original_and_void_is_zero(self):
        from parcel_segrefiner.delineation_losses import OriginalErrorBCEEdgeLoss,ParcelDelineationLoss
        z=torch.randn(2,1,12,12,requires_grad=True);y=torch.rand_like(z)>.5;coarse=~y;v=torch.ones_like(y)
        a,_=OriginalErrorBCEEdgeLoss(1.)(z,y,v,coarse)
        b,_=ParcelDelineationLoss(bce_weight=1.,edge_weight=1.)(z,y,v)
        torch.testing.assert_close(a,b)
        zero,_=OriginalErrorBCEEdgeLoss(3.)(z,y,torch.zeros_like(v),coarse)
        self.assertEqual(float(zero),0.)

    def test_training_uses_original_coarse_even_if_denoising_input_is_gt(self):
        from parcel_segrefiner.delineation_losses import OriginalErrorBCEEdgeLoss
        from parcel_segrefiner.training import train_epoch
        from parcel_segrefiner.epoch_logging import NullBatchWriter
        from parcel_mixed.producer_training import components
        class RecordingLoss(OriginalErrorBCEEdgeLoss):
            observed=None
            def forward(self,z,y,v,original_coarse=None):
                self.observed=original_coarse.clone()
                return super().forward(z,y,v,original_coarse)
        with tempfile.TemporaryDirectory() as f:
            settings,_=fixture(Path(f));c=settings['training']
            with patch('parcel_mixed.engine.SegRefinerLR',TinyRefiner):m,_,opt,_,scaler=components(c,'segrefiner')
            target=torch.ones(2,1,16,16,dtype=torch.bool);coarse=~target
            batch=dict(image=torch.randn(2,10,16,16),target=target,coarse_mask=coarse,valid_mask=torch.ones_like(target))
            class Loader:
                dataset=[0,1]
                def __len__(self):return 1
                def __iter__(self):return iter([batch])
            criterion=RecordingLoss(3.)
            with patch('parcel_segrefiner.training.q_sample',lambda y,*a,**k:y.float()):
                train_epoch(m,Loader(),opt,scaler,criterion,c,1,NullBatchWriter(),0)
            self.assertTrue(torch.equal(criterion.observed,coarse))

    def test_two_cases_isolate_lr_and_keep_original_pretraining(self):
        from scripts.run_segrefiner_error_lr_ablation import case_requests
        original=dict(synthetic_source='/same/synthetic',cascade_reference='/same/cascade',segrefiner_mixed_reference='/same/mixed')
        requests=case_requests(original)
        a,b=requests['error3_lr1e6'],requests['error3_lr3e6']
        self.assertEqual(a['original_error_weight'],3.)
        self.assertEqual(b['original_error_weight'],3.)
        self.assertEqual(a['learning_rate'],1e-6);self.assertEqual(b['learning_rate'],3e-6)
        self.assertEqual(a['synthetic_source'],b['synthetic_source'])
        self.assertEqual({k:v for k,v in a.items() if k!='learning_rate'},{k:v for k,v in b.items() if k!='learning_rate'})

    def test_weighted_training_resume_and_dual_evaluation(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            roots=[Path(f)/name for name in ['direct','resumed']]
            for root in roots:
                settings,_=fixture(root);settings['training']['original_error_weight']=3.
                save_json(root/'config.json',settings)
                proof=read(root/'source_provenance.json');proof['files']['config.json']=digest(root/'config.json')
                save_json(root/'source_provenance.json',proof)
            actual=e.optimize_epoch
            def stop(*args,**kwargs):
                if args[6]==2:raise RuntimeError('stop2')
                return actual(*args,**kwargs)
            with patch('parcel_mixed.engine.SegRefinerLR',TinyRefiner):
                result=e.train(roots[0])
                with patch.object(e,'optimize_epoch',stop),self.assertRaisesRegex(RuntimeError,'stop2'):e.train(roots[1])
                e.train(roots[1])
                for p in ['hrnet','unet2d']:
                    test=e.test(roots[0],p)
                    self.assertEqual(test['checkpoint_sha256'],result['best_checkpoint_sha256'])
                    self.assertIn('original_error_fraction',test['metrics'])
            a,b=[torch.load(root/'training/last_checkpoint.pt',weights_only=False) for root in roots]
            for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
            for param,state in a['optimizer']['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,b['optimizer']['state'][param][key],rtol=0,atol=0)
            self.assertEqual(a['scheduler'],b['scheduler'])


if __name__=='__main__':unittest.main()
