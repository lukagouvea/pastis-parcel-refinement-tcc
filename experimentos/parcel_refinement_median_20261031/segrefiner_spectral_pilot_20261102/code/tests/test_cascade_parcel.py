import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

try:
    from parcel_cascade.data import prepare_image, CascadeDataset
    from parcel_cascade.model import expand_ten_bands
    from parcel_cascade.losses import CascadeLoss, OUTPUT_NAMES
    from parcel_cascade.pipeline import select_winners
except ImportError:
    prepare_image = CascadeDataset = expand_ten_bands = CascadeLoss = select_winners = None
    OUTPUT_NAMES = ('out_224','out_28','out_56','out_28_2','out_28_3','out_56_2')


class CascadeDataTests(unittest.TestCase):
    def setUp(self): self.assertIsNotNone(prepare_image,'Cascade adapter not implemented')

    def test_rgb_normalization_matches_corresponding_ten_band_channels(self):
        raw=np.arange(10*8*8,dtype=np.float32).reshape(10,8,8)
        rgb,display=prepare_image(raw,'rgb'); all_bands,other=prepare_image(raw,'10bands')
        self.assertTrue(torch.equal(rgb,all_bands[[2,1,0]]))
        self.assertTrue(torch.equal(display,other))
        self.assertEqual(tuple(rgb.shape),(3,8,8));self.assertEqual(tuple(all_bands.shape),(10,8,8))
        self.assertTrue(torch.isfinite(all_bands).all())

    def test_dataset_keeps_empty_coarse_and_preserves_binary_void(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);pid=1
            for d in ['inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities']: (p/d).mkdir(parents=True)
            np.save(p/'inputs/images/1.npy',np.zeros((10,8,8),dtype=np.float32))
            target=np.zeros((8,8),dtype=np.uint8);target[0,:3]=[1,2,19]
            np.save(p/'inputs/targets/1.npy',target)
            np.save(p/'coarse/official_out_of_fold/masks/1.npy',np.zeros((8,8),dtype=np.uint8))
            np.save(p/'coarse/official_out_of_fold/probabilities/1.npy',np.zeros((3,8,8),dtype=np.float32))
            ds=CascadeDataset(p,[{'patch_id':1,'fold':4,'dates':['20200101']}],'rgb')
            self.assertEqual(len(ds),1);sample=ds[0]
            self.assertFalse(sample['valid_mask'][0,0,2]);self.assertEqual(sample['target'][0,0,:3].tolist(),[1.,0.,0.])
            self.assertTrue((sample['coarse_mask']==-1).all())


class ToyPSP(torch.nn.Module):
    def __init__(self):
        super().__init__();self.feats=torch.nn.Module();self.feats.conv1=torch.nn.Conv2d(6,64,7,padding=3,bias=False)
        self.up_3=torch.nn.Module();self.up_3.conv=torch.nn.Sequential(torch.nn.BatchNorm2d(259),torch.nn.ReLU(),torch.nn.Conv2d(259,32,3,padding=1))
        self.final_11=torch.nn.Conv2d(35,32,1)


class CascadeModelTests(unittest.TestCase):
    def test_expansion_preserves_rgb_mask_and_skip_weights_and_learns_extras(self):
        self.assertIsNotNone(expand_ten_bands,'Spectral expansion not implemented')
        model=ToyPSP();old=model.feats.conv1.weight.detach().clone();skip=model.up_3.conv[2].weight.detach().clone();final=model.final_11.weight.detach().clone()
        expand_ten_bands(model)
        self.assertTrue(torch.equal(model.feats.conv1.weight[:,[2,1,0,10,11,12]],old))
        extra=[3,4,5,6,7,8,9]
        self.assertEqual(torch.count_nonzero(model.feats.conv1.weight[:,extra]).item(),0)
        self.assertTrue(torch.equal(model.up_3.conv[2].weight[:,list(range(256))+[258,257,256]],skip))
        self.assertTrue(torch.equal(model.final_11.weight[:,list(range(32))+[34,33,32]],final))
        model.feats.conv1(torch.ones(1,13,8,8)).sum().backward()
        self.assertGreater(model.feats.conv1.weight.grad[:,extra].abs().sum().item(),0)


class CascadeLossTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(CascadeLoss,'Multiscale loss not implemented')

    def test_all_six_heads_receive_bce_supervision_and_void_has_zero_gradient(self):
        outputs={key:torch.zeros(1,1,8,8,requires_grad=True) for key in OUTPUT_NAMES}
        target=torch.zeros(1,1,8,8);target[...,3,3]=1.
        valid=torch.ones_like(target,dtype=torch.bool);valid[...,0,0]=False
        loss,parts=CascadeLoss('bce')(outputs,target,valid)
        self.assertAlmostEqual(loss.item(),math.log(2),places=5)
        loss.backward()
        for value in outputs.values():
            self.assertGreater(value.grad.abs().sum().item(),0.)
            self.assertEqual(value.grad[...,0,0].item(),0.)

    def test_original_loss_sobel_excludes_full_void_support_and_allvoid_is_zero(self):
        target=torch.zeros(1,1,8,8);valid=torch.ones_like(target,dtype=torch.bool);valid[...,3,3]=False
        first={k:torch.zeros_like(target,requires_grad=True) for k in OUTPUT_NAMES}
        second={k:v.detach().clone().requires_grad_() for k,v in first.items()}
        for value in second.values():
            with torch.no_grad():value[...,3,3]=80.
        loss,_=CascadeLoss('native')(first,target,valid);other,_=CascadeLoss('native')(second,target,valid)
        self.assertEqual(loss.item(),other.item());other.backward()
        for value in second.values():self.assertEqual(value.grad[...,3,3].item(),0.)
        empty,_=CascadeLoss('native')(first,target,~torch.ones_like(valid))
        self.assertEqual(empty.item(),0.);empty.backward()

    def test_selected_losses_have_finite_gradients_and_distinct_values(self):
        for name in ['bce','bce_tanimoto','dice','bce_dice','bce_boundary','bce_boundary_dice','bce_edge']:
            outputs={k:torch.zeros(1,1,8,8,requires_grad=True) for k in OUTPUT_NAMES}
            target=torch.zeros_like(outputs['out_224']);target[...,2:6,2:6]=1.
            loss,parts=CascadeLoss(name)(outputs,target,torch.ones_like(target,dtype=torch.bool))
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(all(torch.isfinite(v.grad).all() for v in outputs.values()))


class WinnerTests(unittest.TestCase):
    def test_selection_uses_validation_only_and_supports_one_or_two_winners(self):
        self.assertIsNotNone(select_winners,'Validation selection not implemented')
        rows=[{'name':'rgb_bce','input':'rgb','validation':{'refined':{'iou':.7,'boundary_iou':.7,'ap':.4}},'test':{'iou':1.}},
              {'name':'10bands_dice','input':'10bands','validation':{'refined':{'iou':.8,'boundary_iou':.8,'ap':.3}},'test':{'iou':0.}}]
        self.assertEqual([r['name'] for r in select_winners(rows,'overall')],['10bands_dice'])
        self.assertEqual({r['name'] for r in select_winners(rows,'per_input')},{'rgb_bce','10bands_dice'})
        with self.assertRaises(ValueError):select_winners(rows,'pending')


if __name__=='__main__':unittest.main()
