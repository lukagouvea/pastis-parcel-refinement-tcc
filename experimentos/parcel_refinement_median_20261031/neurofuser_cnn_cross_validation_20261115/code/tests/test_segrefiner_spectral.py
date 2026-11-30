"""Catch silent spectral freezing, band permutation and RGB regression."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from parcel_segrefiner.data import SegRefinerDataset, crop_triplet
from parcel_segrefiner.legacy_optimization import configure_stage, build_optimizer
from parcel_segrefiner.training import panel


class SpectralTests(unittest.TestCase):
    def spectral_conv(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_segrefiner.spectral'),
                             'Missing spectral input adaptation')
        from parcel_segrefiner.spectral import SpectralInputConv
        return SpectralInputConv

    def test_zero_initialization_matches_rgb_mask_and_preserves_rng(self):
        cls=self.spectral_conv()
        torch.manual_seed(7)
        old=torch.nn.Conv2d(4,4,3,padding=1)
        state=torch.get_rng_state().clone()
        new=cls(old)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        image=torch.randn(2,10,13,11);mask=torch.rand(2,1,13,11)
        torch.testing.assert_close(new(torch.cat((image,mask),1)),old(torch.cat((image[:,[2,1,0]],mask),1)),atol=2e-6,rtol=1e-5)
        self.assertEqual(new.extra_weight.shape,(4,7,3,3))
        self.assertFalse(new.extra_weight.any())

    def test_all_extra_bands_update_across_stages_and_resume_while_rgb_is_fixed(self):
        cls=self.spectral_conv()
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_blocks=torch.nn.ModuleList([torch.nn.Sequential(cls(torch.nn.Conv2d(4,4,3,padding=1)))])
                self.output=torch.nn.Conv2d(4,1,1)
        model=torch.nn.Module();model.denoise_model=Net()
        first=model.denoise_model.input_blocks[0][0]
        original={k:v.clone() for k,v in first.named_buffers()}
        opt=build_optimizer(model,1e-3,1e-5,.1)
        x=torch.randn(2,11,9,9)
        for stage in ('decoder','late_encoder','full'):
            configure_stage(model,stage)
            self.assertTrue(first.extra_weight.requires_grad)
            opt.zero_grad();model.denoise_model.output(first(x)).square().mean().backward()
            self.assertTrue((first.extra_weight.grad.abs().sum((0,2,3))>0).all())
            before=first.extra_weight.detach().clone();opt.step()
            self.assertTrue(((first.extra_weight-before).abs().sum((0,2,3))>0).all())
            for key,value in first.named_buffers():torch.testing.assert_close(value,original[key],atol=0,rtol=0)
        buffer=io.BytesIO();torch.save({'model':model.state_dict(),'optimizer':opt.state_dict()},buffer);buffer.seek(0)
        state=torch.load(buffer,weights_only=True)
        other=copy.deepcopy(model);other.load_state_dict(state['model'],strict=True)
        other_opt=build_optimizer(other,1e-3,1e-5,.1);other_opt.load_state_dict(state['optimizer'])
        configure_stage(other,'decoder')
        new=other.denoise_model.input_blocks[0][0]
        self.assertTrue(new.extra_weight.requires_grad)
        other_opt.zero_grad();other.denoise_model.output(new(x)).square().mean().backward();other_opt.step()
        self.assertFalse(torch.equal(new.extra_weight,first.extra_weight))
        for key,value in new.named_buffers():torch.testing.assert_close(value,original[key],atol=0,rtol=0)
        spectral=[g for g in other_opt.param_groups if g['name']=='spectral']
        self.assertEqual(len(spectral),1);self.assertEqual(spectral[0]['lr'],1e-3)

    def test_dataset_crop_and_panel_keep_ten_bands_and_identical_rgb_void(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for folder in ('inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities'):
                (root/folder).mkdir(parents=True)
            rng=np.random.default_rng(7);image=rng.uniform(0,10000,(10,8,8)).astype('float32')
            target=np.zeros((8,8),dtype='uint8');target[2:6,2:6]=1;target[3,3]=19;target[4,4]=2
            coarse=(target==1).astype('uint8')
            np.save(root/'inputs/images/1.npy',image);np.save(root/'inputs/targets/1.npy',target)
            np.save(root/'coarse/official_out_of_fold/masks/1.npy',coarse)
            np.save(root/'coarse/official_out_of_fold/probabilities/1.npy',np.stack((1-coarse,coarse,np.zeros_like(coarse))))
            rows=[dict(patch_id=1,fold=4,dates=[20180101])]
            rgb=SegRefinerDataset(root,rows).native(0)
            self.assertIn('image_channels',__import__('inspect').signature(SegRefinerDataset).parameters,
                          'Dataset silently discards extra bands')
            multi=SegRefinerDataset(root,rows,image_channels=10).native(0)
            self.assertEqual(multi['image'].shape,(10,8,8))
            torch.testing.assert_close(multi['image'][[2,1,0]],rgb['image'],atol=0,rtol=0)
            a=crop_triplet(rgb,64,1);b=crop_triplet(multi,64,1)
            # Interpolate uses different vectorized kernels for C=3 and C=10.
            torch.testing.assert_close(a['image'],b['image'][[2,1,0]],atol=3e-7,rtol=1e-6)
            torch.testing.assert_close(a['valid_mask'],b['valid_mask'])
            self.assertFalse(multi['target'][4,4]);self.assertFalse(multi['valid_mask'][3,3])
            np.testing.assert_array_equal(panel(rgb,coarse.astype(bool),coarse),panel(multi,coarse.astype(bool),coarse))
            with self.assertRaises(ValueError):SegRefinerDataset(root,rows,image_channels=4)


if __name__=='__main__':unittest.main()

class PilotTests(unittest.TestCase):
    def test_paired_candidates_accept_only_supported_channel_counts(self):
        from parcel_segrefiner.pilot import pilot_candidates
        candidates=[dict(name='rgb',image_channels=3,texture_weight=0.,tanimoto_weight=0.),
                    dict(name='ten_bands',image_channels=10,texture_weight=0.,tanimoto_weight=0.)]
        self.assertEqual(pilot_candidates(dict(loss_candidates=candidates)),candidates)
        for channels in (1,4,11,True,3.5):
            bad={**candidates[0],'image_channels':channels}
            with self.assertRaises(ValueError):pilot_candidates(dict(loss_candidates=[bad]))

    def test_gpu_certificate_rejects_non_updates_wrong_budget_and_changed_sources(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_segrefiner.channel_preflight'),
                             'Missing mandatory spectral GPU check')
        from parcel_segrefiner.channel_preflight import validate_certificate
        config=dict(batch_size=3,model_size=256)
        proof=dict(status='passed',tested_config=config,source_files={'x.py':'abc'},
                   variants={'rgb':dict(finite=True), 'ten_bands':dict(finite=True,
                       updates_by_band=[.1]*7,original_buffers_unchanged=True)},
                   full_network_equivalent=True,native_predictions_equivalent=True,
                   optimizer_resume_verified=True)
        validate_certificate(proof,config,{'x.py':'abc'})
        for key,value in [('full_network_equivalent',False),('native_predictions_equivalent',False),('optimizer_resume_verified',False)]:
            with self.assertRaises(ValueError):validate_certificate({**proof,key:value},config,{'x.py':'abc'})
        bad=copy.deepcopy(proof);bad['variants']['ten_bands']['updates_by_band'][4]=0
        with self.assertRaises(ValueError):validate_certificate(bad,config,{'x.py':'abc'})
        with self.assertRaises(ValueError):validate_certificate(proof,{**config,'batch_size':2},{'x.py':'abc'})
        with self.assertRaises(ValueError):validate_certificate(proof,config,{'x.py':'changed'})
