from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from test_mixed_producers import fixture as cascade_fixture
from test_mixed_refiners import fixture as old_fixture
from test_segrefiner_synthetic_search import TinyRefiner
from parcel_hrnet.engine import save_json,digest


def fixture(root):
    settings,splits=cascade_fixture(root)
    old,_=old_fixture(root/'seg_source')
    c=old['models']['segrefiner'];c.update(model='segrefiner',loss='bce_edge',producers=settings['producers'],
        initialization='synthetic',mixed_coarse_ratio=dict(real=.8,synthetic_strong=.2),
        conditional_real_producer_probability=dict(hrnet=.5,unet2d=.5))
    settings['training']=c
    save_json(root/'config.json',settings)
    from parcel_mixed.campaign import read
    proof=read(root/'source_provenance.json');proof.update(initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start']))
    proof['files']['config.json']=digest(root/'config.json');save_json(root/'source_provenance.json',proof)
    return settings,splits


class SegDualTests(unittest.TestCase):
    def test_schedules_match_cascade_and_crop_uses_correct_producer(self):
        from parcel_mixed.producers import ProducerMixedCascade,ProducerMixedSegRefiner,source_audit
        from parcel_segrefiner.data import crop_triplet
        with tempfile.TemporaryDirectory() as f:
            c,s=fixture(Path(f));roots=c['producers']
            a=ProducerMixedCascade(roots,s['train'],augment=False)
            b=ProducerMixedSegRefiner(roots,s['train'],augment=False,model_size=64,pad_width=1)
            a.set_epoch(2);b.set_epoch(2)
            for i in range(len(a)):
                x,y=a.native(i),b.native(i)
                np.testing.assert_array_equal(x['coarse_mask'],y['coarse_mask'])
                np.testing.assert_array_equal(x['coarse_probability'],y['coarse_probability'])
                self.assertEqual(x['metadata']['mixture_source'],y['metadata']['mixture_source'])
            self.assertEqual(source_audit(a),source_audit(b))
            b.set_epoch(2)
            self.assertEqual(b[0]['image'].shape,(10,64,64))

    def test_bce_edge_loss_and_trainable_spectral_decoder(self):
        from parcel_mixed import producer_training as e
        from parcel_segrefiner.delineation_losses import masked_edge_loss
        with tempfile.TemporaryDirectory() as f:
            c,_=fixture(Path(f));cfg=c['training']
            with patch('parcel_mixed.engine.SegRefinerLR',TinyRefiner):model,loss,opt,_,_=e.components(cfg,'segrefiner')
            logits=torch.randn(2,1,16,16,requires_grad=True);y=(torch.rand_like(logits)>.5);v=torch.ones_like(y)
            value,parts=loss(logits,y,v)
            self.assertGreater(parts['edge'],0)
            self.assertAlmostEqual(parts['loss'],parts['bce']+parts['edge'],places=5)
            value.backward();self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertTrue(model.denoise_model.input_blocks[0][0].extra_weight.requires_grad)
            self.assertTrue(all(not p.requires_grad for name,p in model.denoise_model.named_parameters() if name.startswith('input_blocks.') and name!='input_blocks.0.0.extra_weight'))

    def test_dual_training_resume_and_both_fold5_tests(self):
        from parcel_mixed import producer_training as e
        with tempfile.TemporaryDirectory() as f:
            roots=[Path(f)/name for name in ['direct','resumed']]
            for root in roots:fixture(root)
            actual=e.optimize_epoch
            def stop(*args,**kwargs):
                if args[6]==2:raise RuntimeError('interrupt2')
                return actual(*args,**kwargs)
            with patch('parcel_mixed.engine.SegRefinerLR',TinyRefiner):
                direct=e.train(roots[0])
                with patch.object(e,'optimize_epoch',stop),self.assertRaisesRegex(RuntimeError,'interrupt2'):e.train(roots[1])
                e.train(roots[1])
                self.assertEqual(direct['model'],'segrefiner')
                for producer in ['hrnet','unet2d']:
                    out=e.test(roots[0],producer)
                    self.assertEqual(out['model'],'segrefiner');self.assertEqual(out['evaluation_fold'],5)
                    self.assertEqual(out['checkpoint_sha256'],direct['best_checkpoint_sha256'])
            a,b=[torch.load(root/'training/last_checkpoint.pt',weights_only=False) for root in roots]
            for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
            for param,state in a['optimizer']['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,b['optimizer']['state'][param][key],rtol=0,atol=0)
            self.assertEqual(a['scheduler'],b['scheduler'])


if __name__=='__main__':unittest.main()
