import importlib.util
import unittest
import torch

class ThreeClassLossTests(unittest.TestCase):
    def loss(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.three_class_loss'),'Missing three-class GDL')
        from parcel_cascade.three_class_loss import masked_multiclass_gdl
        return masked_multiclass_gdl
    def test_inverse_squared_volume_three_class_formula(self):
        fn=self.loss()
        p=torch.tensor([[.7,.6,.2,.1],[.2,.3,.7,.2],[.1,.1,.1,.7]]).reshape(1,3,2,2)
        y=torch.tensor([0,0,1,2]).reshape(1,2,2)
        self.assertAlmostEqual(float(fn(p.log(),y,y!=19)),37/106,places=6)
    def test_margin_errors_are_penalized_even_if_binary_crop_mask_is_identical(self):
        fn=self.loss();y=torch.tensor([0,0,1,2]).reshape(1,2,2)
        x=(torch.nn.functional.one_hot(y,3).permute(0,3,1,2).float()*12-6).requires_grad_()
        wrong=x[:,[2,1,0]]
        self.assertTrue(torch.equal(x.argmax(1)==1,wrong.argmax(1)==1))
        self.assertGreater(float(fn(wrong,y,y!=19)),float(fn(x,y,y!=19))+.1)
        fn(wrong,y,y!=19).backward();self.assertTrue(x.grad[:,2].abs().sum()>0)
    def test_void_and_absent_classes_have_finite_loss_and_zero_void_gradients(self):
        fn=self.loss();x=torch.zeros(2,3,5,5,requires_grad=True);y=torch.zeros(2,5,5,dtype=torch.long)
        y[0,0,0]=19;y[1]=19
        loss=fn(x,y,y!=19);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(x.grad).all())
        self.assertFalse(x.grad[0,:,0,0].any());self.assertFalse(x.grad[1].any())
        allvoid=torch.zeros(1,3,4,4,requires_grad=True);target=torch.full((1,4,4),19,dtype=torch.long)
        loss=fn(allvoid,target,target!=19);loss.backward();self.assertEqual(float(loss),0);self.assertFalse(allvoid.grad.any())

class MulticlassMappingTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.three_class_model'),'Missing three-class Cascade')
        from parcel_cascade import three_class_model
        return three_class_model
    def test_expanded_feedback_conv_preserves_crop_feature_path(self):
        m=self.module();torch.manual_seed(7)
        conv=torch.nn.Conv2d(6,4,3,padding=1);new=m.expand_feedback_conv(conv,3)
        image=torch.randn(2,3,8,8);feedback=torch.randn(2,3,8,8)
        original=conv(torch.cat((image,feedback),1))
        blocks=[]
        for i in range(3):
            block=torch.randn(2,3,8,8);block[:,1]=feedback[:,i];blocks.append(block)
        torch.testing.assert_close(new(torch.cat((image,*blocks),1)),original,atol=2e-6,rtol=1e-5)
        self.assertEqual(new.in_channels,12)
    def test_three_class_head_retains_crop_logit_and_learns_margin(self):
        m=self.module();old=torch.nn.Conv2d(5,1,1);new=m.expand_classifier(old)
        features=torch.randn(2,5,8,8);out=new(features)
        torch.testing.assert_close(out[:,1:2],old(features),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(out[:,0],torch.zeros_like(out[:,0]));torch.testing.assert_close(out[:,2],torch.full_like(out[:,2],-4.))
        out[:,2].sum().backward();self.assertGreater(float(new.weight.grad[2].abs().sum()),0)

if __name__=='__main__':unittest.main()

class ThreeClassDataTests(unittest.TestCase):
    def test_coarse_and_target_margin_are_retained_without_using_gt_as_input(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.three_class_data'),'Missing three-class dataset')
        from parcel_cascade.three_class_data import ThreeClassDataset
        from test_cascade_execution import fixture
        from pathlib import Path
        import tempfile,json,numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);config=json.loads((root/'config.json').read_text());cache=Path(config['coarse_run'])
            rows=json.loads((root/'split_manifest.json').read_text())['train'];base=cache/'coarse/official_out_of_fold';(base/'classes').mkdir()
            for row in rows:
                pid=row['patch_id'];prob=np.load(base/f'probabilities/{pid}.npy');classes=prob.argmax(0).astype('uint8')
                classes[5,5]=2;prob[:,5,5]=[.1,.2,.7]
                np.save(base/f'classes/{pid}.npy',classes);np.save(base/f'probabilities/{pid}.npy',prob)
                target=np.load(cache/f'inputs/targets/{pid}.npy');target[3,3]=2;np.save(cache/f'inputs/targets/{pid}.npy',target)
            ds=ThreeClassDataset(cache,rows,'rgb',True,photometric=dict(probability=1.,brightness=.1,contrast=.1))
            sample=ds.native(0)
            self.assertEqual(sample['target'][3,3],2);self.assertEqual(sample['target'][0,0],19)
            self.assertEqual(sample['coarse_classes'][5,5],2);self.assertNotEqual(sample['coarse_classes'][3,3],2)
            torch.manual_seed(42);batch=ds[0]
            self.assertEqual(batch['coarse_mask'].shape,(3,8,8));self.assertEqual(batch['target'].shape,(8,8))
            self.assertEqual(set(batch['target'].unique().tolist()),{0,1,2,19})
            self.assertTrue(torch.equal(batch['valid_mask'],batch['target']!=19))

class BinaryCollapseTests(unittest.TestCase):
    def test_argmax_crop_below_half_is_kept_margin_is_background_and_void_is_ignored(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.three_class_evaluation'),'Missing three-class evaluation')
        from parcel_cascade.three_class_evaluation import decode_classes,ClassMetrics
        import numpy as np
        p=np.array([[[.35,.05]],[[.4,.05]],[[.25,.9]]],dtype=np.float32)
        classes,mask=decode_classes(p)
        np.testing.assert_array_equal(classes,[[1,2]]);np.testing.assert_array_equal(mask,[[True,False]])
        a=ClassMetrics();a.update(classes,np.array([[1,19]]));r=a.compute()
        self.assertEqual(r['confusion_matrix'],[[0,0,0],[0,1,0],[0,0,0]])
        self.assertEqual(r['iou']['crop'],1.)
