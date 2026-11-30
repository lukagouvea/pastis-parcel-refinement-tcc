import importlib.util
import unittest
import torch
from parcel_cascade.losses import CascadeLoss,OUTPUT_NAMES

class GeneralizedDiceTests(unittest.TestCase):
    def loss(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.generalized_dice'),'GDL not implemented')
        from parcel_cascade.generalized_dice import masked_generalized_dice_loss
        return masked_generalized_dice_loss
    def test_sudre_inverse_squared_volume_formula(self):
        fn=self.loss();p=torch.tensor([.8,.4,.2,.1]).reshape(1,1,2,2)
        target=torch.tensor([1.,0.,0.,0.]).reshape_as(p)
        self.assertAlmostEqual(float(fn(torch.logit(p),target,torch.ones_like(p,dtype=torch.bool))),9/28,places=6)
    def test_void_is_ignored_in_class_volume_loss_and_gradients(self):
        fn=self.loss();x=torch.randn(1,1,5,5,requires_grad=True);y=torch.zeros_like(x);y[:,:,1,1]=1
        valid=torch.ones_like(x,dtype=torch.bool);valid[:,:,2,2]=False
        a=fn(x,y,valid);changed=y.clone();changed[:,:,2,2]=float('nan')
        torch.testing.assert_close(a,fn(x,changed,valid));a.backward();self.assertEqual(x.grad[0,0,2,2],0)
    def test_absent_classes_all_void_and_float16_are_finite(self):
        fn=self.loss()
        for label in (0.,1.):
            x=torch.zeros(2,1,16,16,dtype=torch.float16,requires_grad=True);y=torch.full_like(x,label);valid=torch.ones_like(x,dtype=torch.bool)
            valid[1]=False
            loss=fn(x,y,valid);self.assertAlmostEqual(float(loss),.5,places=5);loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all());self.assertFalse(x.grad[1].any())
        x=torch.randn(1,1,5,5,requires_grad=True);loss=fn(x,torch.zeros_like(x),torch.zeros_like(x,dtype=torch.bool));loss.backward()
        self.assertEqual(float(loss),0);self.assertFalse(x.grad.any())
    def test_gdl_is_used_on_all_six_cascade_heads(self):
        self.loss();criterion=CascadeLoss('gdl')
        outputs={name:torch.zeros(1,1,4,4,requires_grad=True) for name in OUTPUT_NAMES}
        y=torch.zeros(1,1,4,4);valid=torch.ones_like(y,dtype=torch.bool)
        total,parts=criterion(outputs,y,valid);self.assertAlmostEqual(parts['gdl'],.5,places=5)
        self.assertAlmostEqual(float(total),parts['gdl'],places=6);total.backward()
        self.assertTrue(all(x.grad is not None and x.grad.abs().sum()>0 for x in outputs.values()))

class PhotometricTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.augmentation'),'Photometric augmentation missing')
        from parcel_cascade import augmentation
        return augmentation
    def test_brightness_contrast_known_values(self):
        a=self.module();x=torch.tensor([[[.2,.4],[.6,.8]]])
        torch.testing.assert_close(a.adjust_photometric(x,1.1,.9),torch.tensor([[[.253,.451],[.649,.847]]]))
    def test_local_randomness_is_repeatable_per_epoch_without_touching_global_rng(self):
        a=self.module();c=dict(probability=1.,brightness=.1,contrast=.1)
        before=torch.get_rng_state().clone();p=a.photometric_parameters(c,42,2,100)
        self.assertEqual(p,a.photometric_parameters(c,42,2,100));self.assertNotEqual(p,a.photometric_parameters(c,42,3,100))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
    def test_invalid_augmentation_settings_fail(self):
        a=self.module()
        for settings in (dict(probability=2.,brightness=.1,contrast=.1),dict(probability=.5,brightness=-.1,contrast=.1)):
            with self.assertRaises(ValueError):a.photometric_parameters(settings,42,1,1)

if __name__=='__main__':unittest.main()

class DatasetAugmentationTests(unittest.TestCase):
    def test_photo_changes_only_image_preserves_geometric_rng_and_rgb_band_mapping(self):
        import inspect,tempfile
        from pathlib import Path
        from test_cascade_execution import fixture
        from parcel_cascade.data import CascadeDataset
        self.assertIn('photometric',inspect.signature(CascadeDataset).parameters,'Photometry not wired into dataset')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);import json
            s=json.loads((root/'config.json').read_text());rows=json.loads((root/'split_manifest.json').read_text())['train']
            photo=dict(probability=1.,brightness=.1,contrast=.1)
            plain=CascadeDataset(s['coarse_run'],rows,'rgb',True)
            rgb=CascadeDataset(s['coarse_run'],rows,'rgb',True,photometric=photo,seed=42)
            ten=CascadeDataset(s['coarse_run'],rows,'10bands',True,photometric=photo,seed=42)
            rgb.set_epoch(2);ten.set_epoch(2)
            torch.manual_seed(42);a=plain[0];state=torch.get_rng_state().clone()
            torch.manual_seed(42);b=rgb[0];self.assertTrue(torch.equal(state,torch.get_rng_state()))
            self.assertFalse(torch.equal(a['image'],b['image']))
            for key in ('target','coarse_mask','valid_mask'):torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
            torch.manual_seed(42);c=ten[0];torch.testing.assert_close(b['image'],c['image'][[2,1,0]],atol=1e-6,rtol=1e-6)
            validation=CascadeDataset(s['coarse_run'],rows,'rgb',False,photometric=photo,seed=42)
            torch.testing.assert_close(validation[0]['image'],validation.native(0)['model_image'],atol=0,rtol=0)

    def test_training_uses_photometry_and_resume_reproduces_its_epoch_parameters(self):
        import inspect,tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        from test_cascade_execution import fixture,SmallCascade
        from parcel_cascade import engine
        from parcel_cascade.data import CascadeDataset
        self.assertIn('photometric',inspect.signature(CascadeDataset).parameters)
        with tempfile.TemporaryDirectory() as folder:
            roots=[Path(folder)/name for name in ('direct','resume','control')]
            for root in roots:
                root.mkdir();fixture(root)
                if root.name!='control':
                    c=json.loads((root/'config.json').read_text());c['training']['photometric']=dict(probability=1.,brightness=.1,contrast=.1);(root/'config.json').write_text(json.dumps(c))
            candidate=dict(name='rgb_bce',input='rgb',loss='bce');real=engine.train_epoch;calls=0
            def interrupt(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError('pause')
                return real(*args,**kwargs)
            with patch.object(engine,'build_model',lambda checkpoint,mode,device:SmallCascade().to(device)):
                engine.train_candidate(roots[0],candidate)
                with patch.object(engine,'train_epoch',interrupt):
                    with self.assertRaisesRegex(RuntimeError,'pause'):engine.train_candidate(roots[1],candidate)
                engine.train_candidate(roots[1],candidate);engine.train_candidate(roots[2],candidate)
            states=[torch.load(root/'trials/rgb_bce/last_checkpoint.pt',weights_only=False)['model'] for root in roots]
            for k in states[0]:torch.testing.assert_close(states[0][k],states[1][k],atol=0,rtol=0)
            self.assertTrue(any(not torch.equal(states[0][k],states[2][k]) for k in states[0]))
