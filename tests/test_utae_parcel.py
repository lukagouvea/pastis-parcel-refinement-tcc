"""Validate temporal dates/padding, train-only stats, OOF and exact resume."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from parcel_hrnet.engine import save_array,save_json,digest
from parcel_hrnet.data import FOLDS


class UTAEParcelTests(unittest.TestCase):
    def fixture(self,root):
        rows=[]
        for fold in range(1,6):
            pid=fold;t=2+fold%2
            image=np.random.default_rng(pid).integers(1,20,(t,10,32,32),dtype=np.int16)+(1000 if fold==5 else 0)
            target=np.zeros((32,32),np.uint8);target[8:24,8:24]=1;target[8:24,8]=2;target[:2]=19
            save_array(root/f'raw/DATA_S2/S2_{pid}.npy',image)
            save_array(root/f'inputs/images/{pid}.npy',np.median(image,0).astype(np.float32));save_array(root/f'inputs/targets/{pid}.npy',target)
            rows.append(dict(patch_id=pid,fold=fold,dates=[20180901,20180911,20180921][:t],image_sha256=digest(root/f'inputs/images/{pid}.npy'),target_sha256=digest(root/f'inputs/targets/{pid}.npy')))
        save_json(root/'inputs/manifest.json',dict(temporal_mode='median',rows=rows))
        c=dict(model='utae_parcel',dataset_root=str(root/'raw'),epochs=2,folds=[1,2,3,4,5],learning_rate=.001,
            batch_size=2,accumulation_steps=2,eval_batch_size=2,seed=1,num_workers=0,cpu_threads=1,device='cpu',precision='fp32',
            log_every=99,architecture=dict(encoder_widths=[16,16,16,32],decoder_widths=[16,16,16,32],out_conv=[16,3],n_head=4,d_model=32,d_k=4),
            temporal_mode='series',reference_date='2018-09-01',evaluate_train=False)
        save_json(root/'config.json',c);save_json(root/'source_provenance.json',dict(files={},config_sha256=digest(root/'config.json')))
        return c,rows

    def test_dates_padding_and_training_statistics_exclude_test_fold(self):
        from parcel_utae.data import prepare_sequences,datasets_for,collate
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c,rows=self.fixture(root);prepare_sequences(root,c)
            data,manifest=datasets_for(root,c,1)
            expected=np.concatenate([np.load(root/f'raw/DATA_S2/S2_{i}.npy').transpose(1,0,2,3).reshape(10,-1) for i in [1,2,3]],1)
            np.testing.assert_allclose(manifest['normalization']['mean'],expected.mean(1),rtol=0,atol=1e-12)
            np.testing.assert_allclose(manifest['normalization']['std'],expected.std(1),rtol=0,atol=1e-12)
            self.assertLess(max(manifest['normalization']['mean']),30)
            batch=collate([data['train'][0],data['train'][1]])
            self.assertEqual(tuple(batch['image'].shape),(2,3,10,32,32))
            self.assertEqual(batch['positions'][0].tolist(),[0,10,20])
            self.assertEqual(batch['positions'][1].tolist(),[0,10,0])
            self.assertEqual(int(torch.count_nonzero(batch['image'][1,2])),0)
            self.assertTrue(torch.equal(batch['target'][0],torch.from_numpy(np.load(root/'inputs/targets/1.npy').astype('int64'))))

    def test_native_model_uses_dates_and_all_ten_bands_with_three_logits(self):
        from parcel_utae.model import build_model
        torch.set_num_threads(1);torch.manual_seed(1)
        m=build_model(dict(architecture=dict(encoder_widths=[16,16,16,32],decoder_widths=[16,16,16,32],out_conv=[16,3],n_head=4,d_model=32,d_k=4)))
        x=torch.randn(2,3,10,32,32,requires_grad=True);dates=torch.tensor([[0,10,20],[0,10,20]])
        y=m(x,batch_positions=dates);self.assertEqual(tuple(y.shape),(2,3,32,32))
        torch.nn.functional.cross_entropy(y,torch.randint(0,3,(2,32,32))).backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue((x.grad.abs().sum((0,1,3,4))>0).all())
        m.eval()
        with torch.inference_mode():
            a=m(x.detach(),batch_positions=dates);b=m(x.detach(),batch_positions=dates*10)
        self.assertGreater(float((a-b).abs().max()),0)

    def test_resume_and_rotated_heldout_export_are_exact_and_tampering_is_rejected(self):
        from parcel_utae.data import prepare_sequences
        from parcel_utae import engine
        from parcel_utae.campaign import audit_oof
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);a=root/'resumed';a.mkdir();c,_=self.fixture(a);c['folds']=[2];save_json(a/'config.json',c);prepare_sequences(a,c)
            real=engine.run_epoch
            def interrupted(*args,**kwargs):
                if kwargs.get('epoch')==2 and kwargs.get('optimizer') is not None:raise RuntimeError('interrupt')
                return real(*args,**kwargs)
            with patch.object(engine,'run_epoch',interrupted):
                with self.assertRaisesRegex(RuntimeError,'interrupt'):engine.train_fold(a,c,2)
            engine.train_fold(a,c,2);engine.evaluate_fold(a,c,2)
            b=root/'direct';b.mkdir();d,_=self.fixture(b);d['folds']=[2];save_json(b/'config.json',d);prepare_sequences(b,d);engine.train_fold(b,d,2)
            for file in ['last_checkpoint.pt','best_checkpoint.pt']:
                states=[torch.load(p/f'training/fold_2/{file}',map_location='cpu',weights_only=False) for p in [a,b]]
                for k,v in states[0]['state_dict'].items():torch.testing.assert_close(v,states[1]['state_dict'][k],atol=0,rtol=0)
            self.assertEqual(audit_oof(a,c)['patches'],1)
            meta=json.loads((a/'coarse/official_out_of_fold/metadata/1.json').read_text())
            self.assertEqual(meta['folds'],dict(train=[2,3,4],val=[5],test=[1]));self.assertEqual(meta['temporal_mode'],'series')
            p=a/'coarse/official_out_of_fold/masks/1.npy';original=np.load(p);np.save(p,1-original)
            with self.assertRaises(ValueError):audit_oof(a,c)
            np.save(p,original)
            raw_path=a/'raw/DATA_S2/S2_1.npy';raw=np.load(raw_path);raw[0,0,0,0]+=1;np.save(raw_path,raw)
            with self.assertRaisesRegex(ValueError,'Raw time series changed'):engine.evaluate_fold(a,c,2)

    def test_accumulation_matches_valid_pixel_weighted_gradient_for_partial_group(self):
        from parcel_utae.engine import run_epoch
        class LinearTemporal(torch.nn.Module):
            def __init__(self):super().__init__();self.head=torch.nn.Conv2d(10,3,1)
            def forward(self,x,batch_positions=None):return self.head(x.mean(1))
        torch.manual_seed(3);a=LinearTemporal();b=LinearTemporal();b.load_state_dict(a.state_dict())
        images=torch.randn(3,2,10,8,8);targets=torch.randint(0,3,(3,8,8));targets[2,:4]=19
        batches=[]
        for ids in [[0,1],[2]]:
            batches.append(dict(image=images[ids],target=targets[ids],positions=torch.zeros(len(ids),2,dtype=torch.long)))
        c=dict(device='cpu',precision='fp32',accumulation_steps=2,log_every=99)
        oa=torch.optim.SGD(a.parameters(),lr=.01);ob=torch.optim.SGD(b.parameters(),lr=.01)
        metrics,_=run_epoch(a,batches,c,optimizer=oa)
        loss=torch.nn.functional.cross_entropy(b(images),targets,ignore_index=19);loss.backward();ob.step()
        self.assertEqual(metrics['optimizer_updates'],1)
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=1e-7,rtol=1e-5)


if __name__=='__main__':unittest.main()
