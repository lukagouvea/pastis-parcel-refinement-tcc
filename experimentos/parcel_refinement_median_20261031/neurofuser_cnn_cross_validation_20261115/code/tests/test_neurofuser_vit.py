"""Exercise native ViT integration, dropout resume, held-out identity and reports."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from tests import test_parcel_unet2d
from parcel_hrnet.engine import save_json
from parcel_unet2d import engine
from parcel_neurofixer.campaign import audit_export,report


class NeuroFuserViTTests(unittest.TestCase):
    def fixture(self,root,epochs=1):
        c=test_parcel_unet2d.ParcelUNetTests().fixture(root,epochs)
        c.update(model='neurofuser_basic_vit',latent_dim=16,patch_size=8)
        save_json(root/'config.json',c);return c

    def test_native_vit_preserves_resolution_and_receives_all_ten_band_gradients(self):
        torch.set_num_threads(1)
        m=engine.make_model(dict(model='neurofuser_basic_vit',latent_dim=16,patch_size=8))
        self.assertEqual(type(m).__name__,'NeuroFuserBasicViT')
        x=torch.randn(2,10,32,32,requires_grad=True);y=m(x)
        self.assertEqual(tuple(y.shape),(2,3,32,32))
        torch.nn.functional.cross_entropy(y,torch.randint(0,3,(2,32,32))).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.abs().sum((0,2,3))>0).all())

    def test_vit_export_audit_rejects_cnn_identity_and_report_uses_vit_label(self):
        from parcel_segrefiner.metrics import PairedMetrics
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root)
            engine.train_fold(root,c,1);engine.evaluate_fold(root,c,1)
            self.assertEqual(audit_export(root,c)['patches'],1)
            metadata=root/'coarse/official_out_of_fold/metadata/5.json';meta=json.loads(metadata.read_text())
            self.assertEqual(meta['model'],'neurofuser_basic_vit')
            m=PairedMetrics(2);target=np.load(root/'inputs/targets/5.npy');mask=target==1
            m.update(mask,mask,target,mask.astype(float),mask.astype(float));metrics=m.compute();metrics['preservation']={}
            report(root,dict(metrics=metrics,auxiliary_refined_ap_producer_confidence=1.,refiner={}))
            self.assertIn('NeuroFuser ViT',(root/'report/metrics.csv').read_text())
            self.assertNotIn('NeuroFuser CNN',(root/'report/README.md').read_text())
            meta['model']='neurofuser_basic_cnn';save_json(metadata,meta)
            with self.assertRaises(ValueError):audit_export(root,c)

    def test_resume_restores_transformer_dropout_rng_and_selected_weights_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);a=root/'resumed';a.mkdir();c=self.fixture(a,2)
            original=engine.run_epoch
            def interrupt(*args,**kwargs):
                if kwargs.get('epoch')==2 and kwargs.get('optimizer') is not None:raise RuntimeError('interrupt')
                return original(*args,**kwargs)
            with patch.object(engine,'run_epoch',interrupt):
                with self.assertRaisesRegex(RuntimeError,'interrupt'):engine.train_fold(a,c,1)
            engine.train_fold(a,c,1)
            b=root/'direct';b.mkdir();d=self.fixture(b,2);engine.train_fold(b,d,1)
            for filename in ['last_checkpoint.pt','best_checkpoint.pt']:
                saved=[torch.load(p/'training/fold_1'/filename,map_location='cpu',weights_only=False) for p in [a,b]]
                for key,value in saved[0]['state_dict'].items():torch.testing.assert_close(value,saved[1]['state_dict'][key],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
