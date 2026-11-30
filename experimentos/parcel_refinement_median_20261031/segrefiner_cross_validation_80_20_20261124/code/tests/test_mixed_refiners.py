import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import save_json, digest
from test_cascade_agnostic import TinyCascade
from test_segrefiner_synthetic_search import TinyRefiner


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    cache = root/'cache'
    rows=[]; hashes={}
    for pid,fold in [(1,1),(2,2),(3,4),(5,5)]:
        target=np.zeros((32,32),np.uint8);target[5:26,6:25]=1;target[:2]=19
        mask=np.roll(target==1,2,axis=0);classes=mask.astype(np.uint8)
        arrays={f'inputs/images/{pid}.npy':np.random.default_rng(pid).normal(size=(10,32,32)).astype(np.float32),
                f'inputs/targets/{pid}.npy':target,
                f'coarse/official_out_of_fold/masks/{pid}.npy':classes,
                f'coarse/official_out_of_fold/classes/{pid}.npy':classes,
                f'coarse/official_out_of_fold/probabilities/{pid}.npy':np.stack((1-classes,classes,np.zeros_like(classes))).astype(np.float32)}
        for rel,value in arrays.items():
            p=cache/rel;p.parent.mkdir(parents=True,exist_ok=True);np.save(p,value);hashes[rel]=digest(p)
        rel=f'coarse/official_out_of_fold/metadata/{pid}.json'
        save_json(cache/rel,dict(patch_id=pid,geographic_fold=fold,model='unet2d'))
        hashes[rel]=digest(cache/rel)
        rows.append(dict(patch_id=pid,fold=fold,dates=[20180101]))
    save_json(cache/'inputs/manifest.json',dict(temporal_mode='median',rows=rows))
    torch.manual_seed(11)
    cs=root/'cascade_initial.pth';torch.save(TinyCascade().state_dict(),cs)
    ss=root/'seg_initial.pth';torch.save(TinyRefiner().state_dict(),ss)
    sw=root/'seg_warm.pth';torch.save(TinyRefiner(ss,image_channels=10).state_dict(),sw)
    common=dict(coarse_run=str(cache),device='cpu',cpu_threads=1,seed=42,amp=False,amp_initial_scale=1024.,
        epochs=2,patience=6,min_delta=1e-4,batch_size=2,learning_rate=.001,encoder_learning_rate=.0001,
        weight_decay=0.,grad_clip=1.,tensorboard_images=0,boundary_tolerance_pixels=2,model_size=64,pad_width=1,
        image_channels=10,temporal_mode='median',accumulation_steps=1)
    configs=dict(cascade=dict(**common,initial_checkpoint=str(cs),warm_start=str(cs)),
                 segrefiner=dict(**common,initial_checkpoint=str(ss),warm_start=str(sw)))
    config=dict(models=configs,coarse_run=str(cache),existing_oof_authorized=True,
                indirect_test_fold_dependency=True,selection_metric='mean_iou_boundary_iou')
    splits=dict(train=rows[:2],val=rows[2:3],test=rows[3:])
    save_json(root/'config.json',config);save_json(root/'split_manifest.json',splits)
    train_ids={1,2,3};train_hashes={k:v for k,v in hashes.items() if int(Path(k).stem) in train_ids}
    save_json(root/'input_provenance.json',dict(files=train_hashes))
    save_json(root/'test_input_provenance.json',dict(files={k:v for k,v in hashes.items() if int(Path(k).stem)==5}))
    save_json(root/'source_provenance.json',dict(files={n:digest(root/n) for n in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json']},
        checkpoints={name:dict(initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start'])) for name,c in configs.items()}))
    return config,splits


class MixtureTests(unittest.TestCase):
    def test_requested_oof_accepts_documented_test_dependency_but_rejects_wrong_patch(self):
        from parcel_mixed.campaign import audit_oof_metadata
        from parcel_hrnet.data import FOLDS
        row=dict(patch_id=1,fold=1)
        meta=dict(model='unet2d',patch_id=1,geographic_fold=1,producer_fold=2,folds=FOLDS[2],
                  source_provenance_sha256='source',checkpoint_sha256='cp2',temporal_mode='median')
        exposure=audit_oof_metadata(row,meta,'source',{2:'cp2'})
        self.assertTrue(exposure['test5_in_producer_validation'])
        with self.assertRaises(ValueError):audit_oof_metadata(row,{**meta,'patch_id':9},'source',{2:'cp2'})
    def test_exact_eighty_twenty_and_shared_native_masks_across_models(self):
        from parcel_mixed.data import MixedCascade, MixedSegRefiner
        with tempfile.TemporaryDirectory() as f:
            config,splits=fixture(Path(f));cache=config['coarse_run']
            a=MixedCascade(cache,splits['train']);b=MixedSegRefiner(cache,splits['train'],model_size=64,pad_width=1)
            a.set_epoch(2);b.set_epoch(2)
            self.assertEqual(len(a),10);self.assertEqual(len(b),10)
            sources=[];before=[]
            for i in range(10):
                x,y=a.native(i),b.native(i)
                torch.testing.assert_close(x['coarse_mask'],y['coarse_mask'],rtol=0,atol=0)
                sources.append(x['metadata']['mixture_source']);before.append(x['coarse_mask'].numpy().tobytes())
                if i%5<4:
                    expected=np.load(Path(cache)/f'coarse/official_out_of_fold/masks/{splits["train"][i//5]["patch_id"]}.npy')
                    np.testing.assert_array_equal(x['coarse_mask'].numpy(),expected)
            self.assertEqual(sources.count('unet2d_oof'),8);self.assertEqual(sources.count('synthetic_strong'),2)
            self.assertEqual(set(a.synthetic_records),{1,2})
            self.assertEqual(a.synthetic_records,b.synthetic_records)
            a.set_epoch(3)
            self.assertEqual(a.synthetic_records,{})
            self.assertTrue(any(before[i]!=a.native(i)['coarse_mask'].numpy().tobytes() for i in (4,9)))
            a.set_epoch(2)
            self.assertEqual(before,[a.native(i)['coarse_mask'].numpy().tobytes() for i in range(10)])
            self.assertEqual(a[4]['image'].shape[0],10);self.assertEqual(b[4]['image'].shape[0],10)
            with self.assertRaises(ValueError): MixedCascade(cache,splits['test'])
            with self.assertRaises(ValueError): MixedSegRefiner(cache,splits['val'])

    def test_strong_masks_are_truthful_and_never_fill_void(self):
        from parcel_mixed.data import aggressive_mask
        target=np.zeros((64,64),bool);target[10:54,12:52]=True;valid=np.ones_like(target);valid[:4]=False
        observed=[]
        for epoch in range(1,9):
            mask,meta=aggressive_mask(target,valid,42,epoch,17)
            self.assertFalse(mask[~valid].any())
            score=(mask&target).sum()/((mask|target)&valid).sum()
            self.assertAlmostEqual(meta['iou'],score)
            if meta['in_band']:self.assertTrue(.2<=score<=.55)
            else:self.assertEqual(meta['fallback'],'closest_of_32')
            observed.append(score)
        self.assertLess(np.mean(observed),.6)
        for empty,validity in [(np.zeros_like(target),valid),(target,np.zeros_like(valid))]:
            mask,meta=aggressive_mask(empty,validity,42,1,17)
            self.assertFalse(mask[~validity].any());self.assertTrue(np.isfinite(meta['iou']))


class TrainingTests(unittest.TestCase):
    def mocks(self):
        from parcel_mixed import engine as e
        return patch.object(e,'build_cascade',lambda path,mode,device:TinyCascade().to(device)),patch.object(e,'SegRefinerLR',TinyRefiner)

    def test_both_backends_resume_exactly_and_warm_start_at_epoch_zero(self):
        from parcel_mixed import engine as e
        for name in ['cascade','segrefiner']:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as f:
                roots=[Path(f)/n for n in ['direct','resume']]
                for r in roots:fixture(r)
                real=e.optimize_epoch;calls=0
                def interrupted(*args,**kwargs):
                    nonlocal calls
                    calls+=1
                    if calls==2:raise RuntimeError('simulated interruption')
                    return real(*args,**kwargs)
                p,q=self.mocks()
                with p,q:
                    e.train(roots[0],name)
                    with patch.object(e,'optimize_epoch',interrupted):
                        with self.assertRaisesRegex(RuntimeError,'simulated interruption'):e.train(roots[1],name)
                    e.train(roots[1],name)
                a=torch.load(roots[0]/f'training/{name}/last_checkpoint.pt',weights_only=False)
                b=torch.load(roots[1]/f'training/{name}/last_checkpoint.pt',weights_only=False)
                self.assertEqual(a['step'],10)
                for key,v in a['model'].items():torch.testing.assert_close(v,b['model'][key],rtol=0,atol=0)
                self.assertEqual(a['scheduler'],b['scheduler']);self.assertEqual(a['scaler'],b['scaler'])
                for key in ['torch','loader']:torch.testing.assert_close(a['rng'][key],b['rng'][key],rtol=0,atol=0)
                for param,state in a['optimizer']['state'].items():
                    for key,v in state.items():torch.testing.assert_close(v,b['optimizer']['state'][param][key],rtol=0,atol=0)
                self.assertEqual([h['score'] for h in a['history']],[h['score'] for h in b['history']])
                self.assertTrue(e.verify_training(roots[0],name)['warm_start_verified'])
                for epoch in [1,2]:
                    detail=json.loads((roots[0]/f'training/{name}/synthetic_epochs/epoch_{epoch:02d}.json').read_text())
                    self.assertEqual({r['patch_id'] for r in detail['records']},{1,2})
                    self.assertEqual(detail['summary']['patches'],2)
                (roots[0]/f'training/{name}/best_model.pth').write_bytes(b'tampered')
                with self.assertRaises(ValueError):e.verify_training(roots[0],name)

    def test_test_requires_both_trainings_and_seals_selected_results(self):
        from parcel_mixed import engine as e
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);fixture(root)
            with self.assertRaisesRegex(ValueError,'both|Both'):e.test(root,'cascade')
            p,q=self.mocks()
            with p,q:
                for name in ['cascade','segrefiner']:e.train(root,name)
                for name in ['cascade','segrefiner']:
                    result=e.test(root,name)
                    self.assertEqual(result['patches'],1)
                    self.assertTrue(result['indirect_test_fold_dependency'])
                    self.assertFalse(result['independent_outer_test'])
                    self.assertEqual(e.verify_test(root,name),result)
                path=root/'test/segrefiner/evaluation/masks/5.npy';path.write_bytes(b'tampered')
                with self.assertRaises(ValueError):e.verify_test(root,'segrefiner')

    def test_patience_stops_both_and_keeps_exact_warm_start_when_no_improvement(self):
        from parcel_mixed import engine as e
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);config,_=fixture(root)
            for c in config['models'].values():c.update(epochs=5,patience=2,min_delta=1.)
            save_json(root/'config.json',config)
            proof=json.loads((root/'source_provenance.json').read_text());proof['files']['config.json']=digest(root/'config.json');save_json(root/'source_provenance.json',proof)
            p,q=self.mocks()
            with p,q:
                for name in ['cascade','segrefiner']:
                    result=e.train(root,name);self.assertEqual(result['completed_epoch'],2);self.assertEqual(result['best_epoch'],0)
                    selected=torch.load(root/f'training/{name}/best_model.pth',weights_only=True)
                    warm=torch.load(config['models'][name]['warm_start'],weights_only=True)
                    for k,v in warm.items():torch.testing.assert_close(v,selected[k],rtol=0,atol=0)
                    e.verify_training(root,name)

    def test_preflight_requires_both_sources_and_every_band_to_update(self):
        from scripts.run_unet_mixed_refiners import validate_preflight
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);fixture(root)
            p=dict(finite=True,head_update_l1=.1,warm_start_verified=True,sources=['unet2d_oof','synthetic_strong'],extra_band_updates=[.1]*7)
            proof=dict(valid=True,source_sha256=digest(root/'source_provenance.json'),models={n:copy.deepcopy(p) for n in ['cascade','segrefiner']})
            validate_preflight(root,proof)
            proof['models']['cascade']['extra_band_updates'][3]=0
            with self.assertRaises(ValueError):validate_preflight(root,proof)
            proof['models']['cascade']=copy.deepcopy(p);proof['models']['segrefiner']['sources']=['unet2d_oof']
            with self.assertRaises(ValueError):validate_preflight(root,proof)


if __name__=='__main__':unittest.main()
