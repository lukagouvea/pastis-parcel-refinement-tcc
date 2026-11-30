import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from parcel_unet2d.model import UNet2D
from parcel_unet2d.engine import train_fold,evaluate_fold,run_epoch
from scripts.run_unet2d import audit_oof,validate_config
from parcel_hrnet.engine import save_json,digest
from parcel_hrnet.data import FOLDS


class ParcelUNetTests(unittest.TestCase):
    def fixture(self,root,epochs=2):
        settings=dict(model='unet2d',dataset_root=str(root),source_cache=str(root/'inputs'),folds=[1],epochs=epochs,
            batch_size=2,eval_batch_size=2,learning_rate=.001,seed=1,num_workers=0,cpu_threads=1,
            precision='fp32',device='cpu',base_width=2,tensorboard_images=0,log_every=100,max_samples=None,
            temporal_mode='median',timestamp_index=None,epoch_logging=True,log_batches=False)
        rows=[]
        for fold in range(1,6):
            pid=fold;target=np.zeros((32,32),np.uint8);target[7:23,7:23]=1;target[7:23,7]=2;target[:2]=19
            image=np.random.default_rng(pid).random((10,32,32),dtype=np.float32)
            row=dict(patch_id=pid,fold=fold,dates=[20180101,20180201],pixels=target.size,
                sums=image.astype(float).sum((1,2)).tolist(),squared_sums=np.square(image.astype(float)).sum((1,2)).tolist())
            for kind,array,key in [('images',image,'image_sha256'),('targets',target,'target_sha256')]:
                p=root/f'inputs/{kind}/{pid}.npy';p.parent.mkdir(parents=True,exist_ok=True);np.save(p,array);row[key]=digest(p)
            rows.append(row)
        save_json(root/'inputs/manifest.json',dict(rows=rows,temporal_mode='median',timestamp_index=None))
        save_json(root/'input_provenance.json',dict(manifest_sha256=digest(root/'inputs/manifest.json')))
        save_json(root/'config.json',settings);save_json(root/'source_provenance.json',dict(files={}))
        return settings

    def test_conventional_model_has_three_logits_and_learns_with_ten_bands(self):
        torch.set_num_threads(1);model=UNet2D(in_channels=10,num_classes=3,base_width=2)
        x=torch.randn(2,10,32,32);logits=model(x)
        self.assertEqual(tuple(logits.shape),(2,3,32,32))
        logits.square().mean().backward()
        self.assertGreater(float(model.head.weight.grad.abs().sum()),0)
        self.assertTrue((model.encoders[0][0].weight.grad.abs().sum((0,2,3))>0).all())

    def test_epoch_logs_resume_and_normalization_match_the_hrnet_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root,3)
            import parcel_unet2d.engine as engine
            real=engine.run_epoch
            def interrupted(*args,**kwargs):
                if kwargs.get('epoch')==2 and kwargs.get('optimizer') is not None:raise RuntimeError('interrupted')
                return real(*args,**kwargs)
            with patch.object(engine,'run_epoch',interrupted):
                with self.assertRaisesRegex(RuntimeError,'interrupted'):train_fold(root,c,1)
            train_fold(root,c,1)
            other=root/'direct';other.mkdir();d=self.fixture(other,3);train_fold(other,d,1)
            resumed=torch.load(root/'training/fold_1/last_checkpoint.pt',weights_only=False)
            straight=torch.load(other/'training/fold_1/last_checkpoint.pt',weights_only=False)
            for name,value in resumed['state_dict'].items():torch.testing.assert_close(value,straight['state_dict'][name],rtol=0,atol=0)
            split=json.loads((root/'training/fold_1/split_manifest.json').read_text())
            self.assertEqual(split['folds'],FOLDS[1]);self.assertEqual(split['patch_ids'],dict(train=[1,2,3],val=[4],test=[5]))
            self.assertFalse((root/'tensorboard/fold_1/train_batches').exists())
            for side in ('train','val'):
                reader=EventAccumulator(str(root/f'tensorboard/fold_1/{side}')).Reload()
                self.assertEqual([p.step for p in reader.Scalars('loss/loss')],[1,2,3])
                del reader
            import gc;gc.collect()

    def test_export_is_only_held_out_and_audit_detects_missing_or_changed_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root,1);train_fold(root,c,1);evaluate_fold(root,c,1)
            out=root/'coarse/official_out_of_fold';meta=json.loads((out/'metadata/5.json').read_text())
            self.assertEqual(meta['model'],'unet2d');self.assertEqual(meta['folds'],FOLDS[1]);self.assertEqual(meta['geographic_fold'],5)
            audit_oof(root,c)
            original=np.load(out/'masks/5.npy');np.save(out/'masks/5.npy',1-original)
            with self.assertRaises(ValueError):audit_oof(root,c)
            np.save(out/'masks/5.npy',original)
            (out/'masks/5.npy').unlink()
            with self.assertRaises(ValueError):audit_oof(root,c)

    def test_first_epoch_logs_are_replaced_if_no_checkpoint_was_committed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root,2)
            with patch('parcel_unet2d.engine.save_checkpoint',side_effect=RuntimeError('first checkpoint interrupted')):
                with self.assertRaisesRegex(RuntimeError,'first checkpoint interrupted'):train_fold(root,c,1)
            train_fold(root,c,1)
            for side in ('train','val'):
                reader=EventAccumulator(str(root/f'tensorboard/fold_1/{side}')).Reload()
                steps=[p.step for p in reader.Scalars('loss/loss')]
                del reader
                import gc;gc.collect()
                self.assertEqual(steps,[1,2])

    def test_final_epoch_checkpoint_restores_history_after_interrupted_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root,1);train_fold(root,c,1)
            run=root/'training/fold_1';(run/'summary.json').unlink();save_json(run/'history.json',[])
            train_fold(root,c,1)
            self.assertEqual([r['epoch'] for r in json.loads((run/'history.json').read_text())],[1])
            self.assertEqual(json.loads((run/'summary.json').read_text())['epochs'],1)

    def test_whole_void_batch_cannot_update_weights(self):
        torch.manual_seed(1);model=UNet2D(10,3,2);model.eval()
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        batch=dict(image=torch.ones(2,10,32,32),target=torch.full((2,32,32),19,dtype=torch.long),patch_id=torch.tensor([1,2]),geographic_fold=torch.tensor([1,1]))
        before={n:p.clone() for n,p in model.named_parameters()}
        settings=dict(device='cpu',precision='fp32',log_every=100,temporal_mode='median')
        metrics,_=run_epoch(model,[batch],settings,optimizer=optimizer,epoch=1)
        self.assertEqual(metrics['valid_pixels'],0)
        for n,p in model.named_parameters():torch.testing.assert_close(p,before[n],rtol=0,atol=0)

    def test_oof_arrays_match_target_shape_and_class_confidence_allowing_roundoff_ties(self):
        from scripts.run_unet2d import validate_oof_arrays
        classes=np.ones((8,8),np.uint8);mask=np.ones_like(classes)
        p=np.stack((np.full((8,8),.5),np.full((8,8),.5),np.zeros((8,8)))).astype(np.float32)
        validate_oof_arrays(mask,classes,p,(8,8)) # preserve original hard class on a probability tie
        wrong=np.stack((np.ones((8,8)),np.zeros((8,8)),np.zeros((8,8)))).astype(np.float32)
        with self.assertRaises(ValueError):validate_oof_arrays(mask,classes,wrong,(8,8))
        with self.assertRaises(ValueError):validate_oof_arrays(mask,classes,p,(16,16))

    def test_production_config_enforces_median_three_class_oof_protocol(self):
        c=json.loads((Path(__file__).resolve().parents[1]/'configs/unet2d_temporal_median.json').read_text());validate_config(c)
        for changes in (dict(temporal_mode='first'),dict(folds=[1]),dict(epochs=60),dict(num_classes=20),dict(auxiliary_weight=.4)):
            with self.assertRaises(ValueError):validate_config({**c,**changes})


if __name__=='__main__':unittest.main()
