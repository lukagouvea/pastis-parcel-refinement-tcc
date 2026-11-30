import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_segrefiner.legacy_optimization import build_optimizer, configure_stage
from parcel_segrefiner.spectral import SpectralInputConv
from parcel_segrefiner.synthetic_search import search_candidates, selection_score, run_trial, validate_splits, validate_preflight_certificate, make_preflight_loader, trial_config


ROOT = Path(__file__).resolve().parents[1]


class TinyDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(4,4,1))])
        self.out = torch.nn.Conv2d(4,1,1)

    def forward(self, value, timesteps=None):
        return self.out(torch.tanh(self.input_blocks[0](value)))


class TinyRefiner(torch.nn.Module):
    def __init__(self, checkpoint=None, device='cpu', model_size=64, pad_width=1, image_channels=3):
        super().__init__()
        self.denoise_model = TinyDenoiser()
        if checkpoint:
            self.load_state_dict(torch.load(checkpoint, weights_only=True))
        if image_channels == 10:
            self.denoise_model.input_blocks[0][0] = SpectralInputConv(self.denoise_model.input_blocks[0][0])
        self.image_channels = image_channels
        self.to(device)

    @torch.inference_mode()
    def refine(self, image, coarse_mask, seed=42):
        if not coarse_mask.any():
            return coarse_mask.copy(), np.zeros_like(coarse_mask, dtype=np.float32)
        value = torch.cat((image, torch.as_tensor(coarse_mask)[None].float()),0)[None]
        probability = self.denoise_model(value).sigmoid()[0,0].cpu().numpy()
        return probability >= .5, probability


class SearchConfigurationTests(unittest.TestCase):
    def settings(self):
        return dict(image_channels=[3,10], learning_rates=dict(adamw=[3e-6,1e-5,3e-5],sgd=[1e-3,3e-3,1e-2]),
                    epochs_per_candidate=3,validation_subset_size=64)

    def test_factorial_grid_keeps_lr_ranges_separate_and_names_unique(self):
        candidates = search_candidates(self.settings())
        self.assertEqual(len(candidates),12)
        self.assertEqual(len({c['name'] for c in candidates}),12)
        for channels in (3,10):
            self.assertEqual(sorted(c['learning_rate'] for c in candidates if c['image_channels']==channels and c['optimizer']=='adamw'),[3e-6,1e-5,3e-5])
            self.assertEqual(sorted(c['learning_rate'] for c in candidates if c['image_channels']==channels and c['optimizer']=='sgd'),[1e-3,3e-3,1e-2])
        for bad in [dict(learning_rates={'adam': [1e-5]}),dict(image_channels=[7]),dict(learning_rates={'adamw':[float('nan')]}),dict(epochs_per_candidate=0)]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                search_candidates({**self.settings(),**bad})

    def test_selection_uses_hrnet_object_score_instead_of_own_confidence_or_iou(self):
        a=dict(refined=dict(ap=.9,iou=.9),confidence_diagnostics=dict(refined_mask_coarse_score_ap50=.3))
        b=dict(refined=dict(ap=.2,iou=.8),confidence_diagnostics=dict(refined_mask_coarse_score_ap50=.4))
        self.assertEqual(selection_score(a),.3)
        self.assertGreater(selection_score(b),selection_score(a))
        with self.assertRaises(ValueError):selection_score(dict(refined=dict(ap=.9)))

    def test_test_fold_and_overlap_cannot_enter_training_or_validation(self):
        valid=dict(train=[dict(patch_id=1,fold=1)],val_subset=[dict(patch_id=2,fold=4)],val_full=[dict(patch_id=2,fold=4)])
        validate_splits(valid)
        for section in ('train','val_subset','val_full'):
            bad=copy.deepcopy(valid);bad[section][0]['fold']=5
            with self.assertRaises(ValueError):validate_splits(bad)
        bad=copy.deepcopy(valid);bad['train'][0]['patch_id']=2
        with self.assertRaises(ValueError):validate_splits(bad)

    def test_preflight_must_cover_every_candidate_and_extra_band_updates(self):
        candidates=search_candidates(self.settings())
        proof=dict(status='passed',source_provenance_sha256='source',initial_checkpoint_sha256='weights',
                   candidates=candidates,rgb_ten_band_equivalent=True,variants={})
        for candidate in candidates:
            proof['variants'][candidate['name']]=dict(finite=True,parameter_update_l1=.1,
                  extra_band_updates=[.1]*7 if candidate['image_channels']==10 else [],original_buffers_unchanged=True)
        validate_preflight_certificate(proof,'source','weights',candidates)
        for key,value in [('source_provenance_sha256','other'),('rgb_ten_band_equivalent',False)]:
            with self.assertRaises(ValueError):validate_preflight_certificate({**proof,key:value},'source','weights',candidates)
        bad=copy.deepcopy(proof);bad['variants'].pop(candidates[-1]['name'])
        with self.assertRaises(ValueError):validate_preflight_certificate(bad,'source','weights',candidates)
        bad=copy.deepcopy(proof)
        ten=next(c for c in candidates if c['image_channels']==10)
        bad['variants'][ten['name']]['extra_band_updates'][0]=0.
        with self.assertRaises(ValueError):validate_preflight_certificate(bad,'source','weights',candidates)


class OptimizerTests(unittest.TestCase):
    def test_updates_frozen_groups_and_serialized_resume_for_both_optimizers(self):
        torch.set_num_threads(1)
        for optimizer_name in ('adamw','sgd'):
            for channels in (3,10):
                with self.subTest(optimizer=optimizer_name,channels=channels):
                    torch.manual_seed(42)
                    model=TinyRefiner(image_channels=channels)
                    configure_stage(model,'decoder')
                    opt=build_optimizer(model,.01,.001,0.,optimizer=optimizer_name)
                    self.assertIsInstance(opt,torch.optim.AdamW if optimizer_name=='adamw' else torch.optim.SGD)
                    self.assertEqual([g['name'] for g in opt.param_groups],['denoiser','encoder']+(['spectral'] if channels==10 else []))
                    before={k:v.clone() for k,v in model.state_dict().items()}
                    value=torch.ones(1,channels+1,4,4)
                    def step(net,optimizer):
                        optimizer.zero_grad();net.denoise_model(value).square().mean().backward();optimizer.step()
                    step(model,opt)
                    self.assertFalse(torch.equal(before['denoise_model.out.weight'],model.state_dict()['denoise_model.out.weight']))
                    if channels==3:
                        torch.testing.assert_close(before['denoise_model.input_blocks.0.0.weight'],model.state_dict()['denoise_model.input_blocks.0.0.weight'])
                    else:
                        self.assertTrue((model.denoise_model.input_blocks[0][0].extra_weight.abs().sum((0,2,3))>0).all())
                        torch.testing.assert_close(before['denoise_model.input_blocks.0.0.rgb_mask_weight'],model.denoise_model.input_blocks[0][0].rgb_mask_weight)
                    buffer=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),buffer);buffer.seek(0)
                    saved=torch.load(buffer,weights_only=False)
                    restored=TinyRefiner(image_channels=channels);restored.load_state_dict(saved['model']);configure_stage(restored,'decoder')
                    restored_opt=build_optimizer(restored,.01,.001,0.,optimizer=optimizer_name);restored_opt.load_state_dict(saved['optimizer'])
                    step(model,opt);step(restored,restored_opt)
                    for key,value in model.state_dict().items():torch.testing.assert_close(value,restored.state_dict()[key],rtol=0,atol=0)


class TrainingResumeTests(unittest.TestCase):
    def prepare(self, root, optimizer_name, channels=3):
        cache=root/'cache'
        for name in ['inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities']:
            (cache/name).mkdir(parents=True)
        rows=[]
        for pid,fold in [(1,1),(2,2),(3,4)]:
            target=np.zeros((8,8),np.uint8);target[2:6,2:6]=1;target[0,0]=19
            mask=(target==1).astype(np.uint8)
            np.save(cache/f'inputs/images/{pid}.npy',np.arange(640,dtype=np.float32).reshape(10,8,8))
            np.save(cache/f'inputs/targets/{pid}.npy',target)
            np.save(cache/f'coarse/official_out_of_fold/masks/{pid}.npy',mask)
            np.save(cache/f'coarse/official_out_of_fold/probabilities/{pid}.npy',np.stack((1-mask,mask,np.zeros_like(mask))).astype(np.float32))
            rows.append(dict(patch_id=pid,fold=fold,dates=[20180101],coarse_area=int(mask.sum())))
        initial=root/'initial.pth';torch.manual_seed(42);torch.save(TinyRefiner().state_dict(),initial)
        base=json.loads((ROOT/'configs/segrefiner_hrnet.json').read_text())
        base.update(coarse_run=str(cache),initial_checkpoint=str(initial),device='cpu',amp=False,model_size=64,pad_width=1,
                    batch_size=1,synthetic_repeats=2,synthetic_identity_probability=.1,training_source='synthetic',texture_weight=0.,tensorboard_images=0)
        settings=dict(base_config=base,image_channels=[channels],learning_rates={optimizer_name:[.001]},epochs_per_candidate=2,validation_subset_size=1)
        (root/'search_config.json').write_text(json.dumps(settings))
        (root/'split_manifest.json').write_text(json.dumps(dict(train=rows[:2],val_subset=rows[2:],val_full=rows[2:])))
        (root/'source_provenance.json').write_text('{}')
        return search_candidates(settings)[0]['name']

    def test_gpu_preflight_batch_contains_each_declared_patch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.prepare(root,'adamw')
            settings=json.loads((root/'search_config.json').read_text())
            c=trial_config(settings,search_candidates(settings)[0]);c['batch_size']=2
            rows=json.loads((root/'split_manifest.json').read_text())['train']
            loader=make_preflight_loader(rows,c)
            self.assertEqual(len(loader),1)
            self.assertEqual(next(iter(loader))['patch_id'].tolist(),[1,2])

    def test_interrupted_epoch_repeats_exactly_with_synthetic_rng_and_optimizer_state(self):
        import parcel_segrefiner.synthetic_search as search

        for optimizer_name,channels in [('adamw',3),('sgd',3),('adamw',10),('sgd',10)]:
            with self.subTest(optimizer=optimizer_name,channels=channels),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);straight=root/'straight';straight.mkdir();resumed=root/'resumed';resumed.mkdir()
                name=self.prepare(straight,optimizer_name,channels);other=self.prepare(resumed,optimizer_name,channels)
                with patch.object(search,'SegRefinerLR',TinyRefiner):run_trial(straight,name)
                real_epoch=search.train_epoch
                def interrupted(*args,**kwargs):
                    if args[6]==2:raise RuntimeError('simulated interruption')
                    return real_epoch(*args,**kwargs)
                with patch.object(search,'SegRefinerLR',TinyRefiner),patch.object(search,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):run_trial(resumed,other)
                with patch.object(search,'SegRefinerLR',TinyRefiner):run_trial(resumed,other)
                a=torch.load(straight/name/'last_checkpoint.pt',weights_only=False)
                b=torch.load(resumed/name/'last_checkpoint.pt',weights_only=False)
                self.assertEqual(a['epoch'],2);self.assertEqual(b['epoch'],2)
                self.assertEqual(a['best_epoch'],b['best_epoch'])
                for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
                self.assertEqual(a['history'][-1]['validation_score'],b['history'][-1]['validation_score'])
                summary_path=straight/name/'summary.json';original_summary=summary_path.read_text()
                altered=json.loads(original_summary);altered['full_ap50_hrnet']=.99
                summary_path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):run_trial(straight,name)
                summary_path.write_text(original_summary)
                probability=straight/name/'validation_full/probabilities/3.npy'
                np.save(probability,np.zeros_like(np.load(probability,allow_pickle=False)))
                with self.assertRaises(ValueError):run_trial(straight,name)


if __name__=='__main__':unittest.main()
