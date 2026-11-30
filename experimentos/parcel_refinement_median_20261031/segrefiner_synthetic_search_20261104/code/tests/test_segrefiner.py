import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import numpy as np
import torch

from parcel_segrefiner.data import SegRefinerDataset, crop_triplet
from parcel_segrefiner.model import SegRefinerLR
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.training import validate_config
from parcel_segrefiner.legacy_optimization import DenoisingLoss


class DataTests(unittest.TestCase):
    def test_first_timestamp_rgb_and_binary_target_preserve_void(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            for kind in ('images','targets'):
                (p/'inputs'/kind).mkdir(parents=True)
            (p/'coarse/official_out_of_fold/masks').mkdir(parents=True)
            (p/'coarse/official_out_of_fold/probabilities').mkdir(parents=True)
            (p/'coarse/official_out_of_fold/metadata').mkdir(parents=True)
            image=np.broadcast_to(np.arange(16,dtype=np.float32).reshape(4,4),(10,4,4)).copy()
            target=np.array([[1,2,0,19]]*4,dtype=np.uint8)
            coarse=(target==1).astype(np.uint8)
            np.save(p/'inputs/images/7.npy',image)
            np.save(p/'inputs/targets/7.npy',target)
            np.save(p/'coarse/official_out_of_fold/masks/7.npy',coarse)
            np.save(p/'coarse/official_out_of_fold/probabilities/7.npy',np.stack([1-coarse,coarse,np.zeros_like(coarse)]).astype(float))
            ds=SegRefinerDataset(p,[{'patch_id':7,'fold':5,'dates':[20180101]}],augment=False)
            sample=ds.native(0)
            np.testing.assert_array_equal(sample['target'].numpy(),[[1,0,0,0]]*4)
            np.testing.assert_array_equal(sample['valid_mask'].numpy(),[[1,1,1,0]]*4)
            self.assertEqual(sample['metadata']['timestamp'],'20180101')
            self.assertEqual(sample['image'].shape,(3,4,4))

    def test_empty_coarse_crop_is_full_patch_and_augments_are_shared(self):
        sample={'image':torch.ones(3,4,4),'coarse_mask':torch.zeros(4,4,dtype=torch.bool),
                'target':torch.ones(4,4,dtype=torch.bool),'valid_mask':torch.ones(4,4,dtype=torch.bool),
                'metadata':{'patch_id':1}}
        sample['valid_mask'][1,2]=False
        sample['target'][1,2]=False
        triplet=crop_triplet(sample,model_size=64,pad_width=20,augment=True)
        self.assertEqual(triplet['image'].shape,(3,64,64))
        self.assertEqual(triplet['target'].shape,(1,64,64))
        torch.testing.assert_close(triplet['target'],triplet['valid_mask'])
        self.assertFalse(triplet['coarse_mask'].any())


class TimeConv(torch.nn.Conv2d):
    def forward(self,value,timesteps):return super().forward(value)


class SmallDenoiser(SegRefinerLR):
    """Exercise the real diffusion and paste paths with an inexpensive denoiser."""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.denoise_model=TimeConv(4,1,1)
        torch.nn.init.zeros_(self.denoise_model.weight)
        torch.nn.init.constant_(self.denoise_model.bias,1.)
        self.test_cfg={'model_size':64,'pad_width':1}
        self.betas_cumprod=np.linspace(.8,0,6)
        self.betas_cumprod_prev=np.insert(self.betas_cumprod[:-1],0,1)
        self.num_timesteps=6


class ModelTests(unittest.TestCase):
    def test_one_pixel_coarse_is_refined_without_512_bypass(self):
        model=SmallDenoiser()
        coarse=np.zeros((8,8),dtype=bool);coarse[3,3]=True
        refined,probability=model.refine(torch.zeros(3,8,8),coarse,seed=42)
        self.assertGreater(int(refined.sum()),1)
        self.assertTrue(np.any((probability>0)&(probability<1)))
        np.testing.assert_array_equal(refined,probability>=.5)

    def test_empty_coarse_stays_empty(self):
        mask,prob=SmallDenoiser().refine(torch.zeros(3,8,8),np.zeros((8,8)),seed=42)
        self.assertFalse(mask.any());self.assertFalse(prob.any())


class MetricTests(unittest.TestCase):
    def test_empty_prediction_counts_and_void_predictions_are_ignored(self):
        target=np.array([[1,19],[0,2]],dtype=np.uint8)
        a=PairedMetrics();b=PairedMetrics()
        empty=np.zeros((2,2),dtype=np.uint8)
        a.update(empty,empty,target,empty.astype(float),empty.astype(float))
        changed=empty.copy();changed[0,1]=1
        b.update(changed,changed,target,np.ones((2,2)),np.ones((2,2)))
        self.assertEqual(a.compute(),b.compute())
        self.assertEqual(a.compute()['refined']['patches'],1)
        self.assertEqual(a.compute()['refined']['recall'],0.)

    def test_void_labels_do_not_affect_loss_or_gradients(self):
        valid=torch.ones((1,1,8,8),dtype=torch.bool);valid[:,:,3,3]=False
        target=torch.zeros((1,1,8,8));changed=target.clone();changed[:,:,3,3]=1
        loss_fn=DenoisingLoss()
        logits=torch.zeros_like(target,requires_grad=True)
        loss,_=loss_fn(logits,target,valid)
        other,_=loss_fn(logits,changed,valid)
        torch.testing.assert_close(loss,other)
        loss.backward()
        self.assertEqual(logits.grad[0,0,3,3].item(),0.)

    def test_config_rejects_bypass_or_overlap(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/segrefiner_hrnet.json').read_text())
        validate_config(config)
        with self.assertRaises(ValueError):validate_config({**config,'area_thr':512})
        with self.assertRaises(ValueError):validate_config({**config,'splits':{'train':[1,2,3],'val':[3,4],'test':[5]}})


class ExecutionTests(unittest.TestCase):
    def test_live_cli_dispatches_execution_to_frozen_script(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);frozen=root/'code/scripts/run_segrefiner_hrnet.py'
            frozen.parent.mkdir(parents=True)
            marker=root/'used_frozen_code.txt'
            frozen.write_text('from pathlib import Path\nPath('+repr(str(marker))+').write_text("frozen")\n')
            script=Path(__file__).resolve().parents[1]/'scripts/run_segrefiner_hrnet.py'
            result=subprocess.run([sys.executable,str(script),'train','--run',str(root)],capture_output=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            self.assertTrue(marker.exists())


if __name__=='__main__':unittest.main()
