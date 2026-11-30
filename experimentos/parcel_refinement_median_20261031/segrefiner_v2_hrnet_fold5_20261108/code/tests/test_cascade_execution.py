import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from parcel_cascade import engine
from parcel_cascade.losses import OUTPUT_NAMES
from parcel_cascade.pipeline import selected_candidate


class SmallCascade(torch.nn.Module):
    """Small spatial model exercising real data, optimization and checkpoint code."""
    def __init__(self):super().__init__();self.conv=torch.nn.Conv2d(4,1,3,padding=1)
    def forward(self,image,coarse):
        output=self.conv(torch.cat((image,coarse),1))
        return {key:output for key in OUTPUT_NAMES}


def fixture(root):
    cache=root/'cache'
    for folder in ['inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities']:(cache/folder).mkdir(parents=True)
    rows=[]
    for pid,fold in [(1,1),(2,2),(3,4),(4,5)]:
        rng=np.random.default_rng(pid)
        np.save(cache/f'inputs/images/{pid}.npy',rng.normal(size=(10,8,8)).astype(np.float32))
        target=np.zeros((8,8),dtype=np.uint8);target[1:4,2:5]=1;target[0,0]=19
        np.save(cache/f'inputs/targets/{pid}.npy',target)
        coarse=np.zeros_like(target);coarse[2:5,2:5]=1
        np.save(cache/f'coarse/official_out_of_fold/masks/{pid}.npy',coarse)
        probabilities=np.stack((1-coarse,coarse,np.zeros_like(coarse))).astype(np.float32)
        np.save(cache/f'coarse/official_out_of_fold/probabilities/{pid}.npy',probabilities)
        rows.append(dict(patch_id=pid,fold=fold,dates=['20200101']))
    splits=dict(train=rows[:2],val_subset=rows[2:3],val_full=rows[2:3],test=rows[3:])
    (root/'split_manifest.json').write_text(json.dumps(splits))
    c=dict(seed=42,device='cpu',amp=False,cpu_threads=1,batch_size=1,learning_rate=.001,weight_decay=0.,milestones=[15,24],grad_clip=1.,patience=6,min_delta=1e-4,boundary_tolerance_pixels=2,tensorboard_images=0)
    settings=dict(training=c,pilot_epochs=2,full_epochs=2,initial_checkpoint='unused',coarse_run=str(cache),smoke_test=False)
    (root/'config.json').write_text(json.dumps(settings))


class ExecutionTests(unittest.TestCase):
    def test_cached_test_does_not_accept_a_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);candidate=dict(name='rgb_bce',input='rgb',loss='bce')
            (root/'selection.json').write_text(json.dumps({'winners':[candidate]}))
            run=root/'full/rgb_bce';(run/'test').mkdir(parents=True)
            (run/'best_model.pth').write_bytes(b'original')
            (run/'summary.json').write_text(json.dumps({'full_training':True,'checkpoint_sha256':hashlib.sha256(b'original').hexdigest()}))
            (run/'test/provenance_audit.json').write_text('{}')
            (run/'test/metrics.json').write_text('{"stale":true}')
            (run/'best_model.pth').write_bytes(b'changed')
            with self.assertRaises(ValueError):engine.final_test(root,candidate)

    def test_interrupted_training_resumes_with_identical_augmentation_and_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);direct=root/'direct';resumed=root/'resumed';direct.mkdir();resumed.mkdir()
            fixture(direct);fixture(resumed)
            candidate=dict(name='rgb_bce',input='rgb',loss='bce')
            def build(checkpoint,mode,device):return SmallCascade().to(device)
            real_epoch=engine.train_epoch;calls=0
            def interrupt_second(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError('simulated interruption')
                return real_epoch(*args,**kwargs)
            with patch.object(engine,'build_model',build):
                engine.train_candidate(direct,candidate)
                with patch.object(engine,'train_epoch',interrupt_second):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):engine.train_candidate(resumed,candidate)
                self.assertFalse((resumed/'trials/rgb_bce/summary.json').exists())
                engine.train_candidate(resumed,candidate)
            a=torch.load(direct/'trials/rgb_bce/last_checkpoint.pt',weights_only=False)
            b=torch.load(resumed/'trials/rgb_bce/last_checkpoint.pt',weights_only=False)
            self.assertEqual(a['epoch'],2);self.assertEqual(b['epoch'],2)
            for key in a['model']:self.assertTrue(torch.equal(a['model'][key],b['model'][key]),key)
            self.assertTrue(torch.equal(a['rng']['loader'],b['rng']['loader']))
            self.assertEqual(a['best_epoch'],b['best_epoch'])

    def test_test_stage_requires_full_training_and_validation_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);candidate=dict(name='rgb_bce',input='rgb',loss='bce')
            with self.assertRaises(FileNotFoundError):engine.final_test(root,candidate)
            (root/'selection.json').write_text(json.dumps({'winners':[]}))
            with self.assertRaises(ValueError):engine.final_test(root,candidate)
            (root/'selection.json').write_text(json.dumps({'winners':[candidate]}))
            (root/'full/rgb_bce').mkdir(parents=True)
            (root/'full/rgb_bce/summary.json').write_text(json.dumps({'full_training':False}))
            with self.assertRaises(ValueError):engine.final_test(root,candidate)


if __name__=='__main__':unittest.main()
