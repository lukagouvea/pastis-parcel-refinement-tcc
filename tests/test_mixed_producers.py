import copy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import digest,save_json
from test_mixed_refiners import fixture as old_fixture
from test_cascade_agnostic import TinyCascade


def fixture(root):
    old,splits=old_fixture(root);unet=Path(old['coarse_run']);hrnet=root/'hrnet'
    shutil.copytree(unet,hrnet)
    for row in sum(splits.values(),[]):
        pid=row['patch_id'];base=hrnet/'coarse/official_out_of_fold'
        mask=np.roll(np.load(base/f'masks/{pid}.npy'),3,axis=1)
        np.save(base/f'masks/{pid}.npy',mask);np.save(base/f'classes/{pid}.npy',mask)
        prob=np.stack((1-mask,mask,np.zeros_like(mask))).astype(np.float32)
        np.save(base/f'probabilities/{pid}.npy',prob)
    c=old['models']['cascade'];c.update(producers=dict(hrnet=str(hrnet),unet2d=str(unet)))
    settings=dict(training=c,producers=c['producers'],existing_oof_authorized=True,indirect_test_fold_dependency=True,
        independent_outer_test=False,selection_metric='mean_geometry_both_producers',mixture_ratio=dict(real=.8,synthetic_strong=.2))
    save_json(root/'config.json',settings)
    for filename,rows in [('input_provenance.json',splits['train']+splits['val']),('test_input_provenance.json',splits['test'])]:
        from parcel_mixed.campaign import input_paths
        save_json(root/filename,dict(producers={name:{rel:digest(Path(cache)/rel) for rel in input_paths(rows)}
            for name,cache in c['producers'].items()}))
    save_json(root/'source_provenance.json',dict(files={n:digest(root/n) for n in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json']},
        initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start'])))
    return settings,splits


class ProducerDataTests(unittest.TestCase):
    def test_sampling_replay_and_aligned_source_pairs(self):
        from parcel_mixed.producers import ProducerMixedCascade,producer_for,source_audit
        with tempfile.TemporaryDirectory() as f:
            config,splits=fixture(Path(f));roots=config['producers'];data=ProducerMixedCascade(roots,splits['train'],augment=False)
            data.set_epoch(2);torch_state=torch.get_rng_state().clone();before={}
            for i in reversed(range(len(data))):
                x=data.native(i);before[i]=x['coarse_mask'].clone()
                if i%5<4:
                    producer=producer_for(42,2,int(x['metadata']['patch_id']),i%5)
                    self.assertEqual(x['metadata']['mixture_source'],producer+'_oof')
                    base=Path(roots[producer])/'coarse/official_out_of_fold'
                    np.testing.assert_array_equal(x['coarse_mask'],np.load(base/f'masks/{x["metadata"]["patch_id"]}.npy'))
                    np.testing.assert_array_equal(x['coarse_probability'],np.load(base/f'probabilities/{x["metadata"]["patch_id"]}.npy')[1])
            self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
            audit=source_audit(data)
            self.assertEqual(sum(audit['counts'].values()),10);self.assertEqual(audit['counts']['synthetic_strong'],2)
            self.assertEqual(sum(audit['counts'][k] for k in ['hrnet_oof','unet2d_oof']),8)
            data.set_epoch(3);self.assertEqual(data.consumed,{})
            data.set_epoch(2)
            for i in range(len(data)):torch.testing.assert_close(data.native(i)['coarse_mask'],before[i],rtol=0,atol=0)
            draws=[producer_for(42,e,p,s) for e in range(1,5) for p in range(100) for s in range(4)]
            self.assertTrue(.45<draws.count('hrnet')/len(draws)<.55)
            self.assertTrue(any(producer_for(42,1,p,s)!=producer_for(42,2,p,s) for p in range(20) for s in range(4)))

    def test_synthetic_ignores_real_and_coverage_and_fold_checks(self):
        from parcel_mixed.producers import ProducerMixedCascade,source_audit
        with tempfile.TemporaryDirectory() as f:
            c,s=fixture(Path(f));a=ProducerMixedCascade(c['producers'],s['train']);a.set_epoch(1)
            with self.assertRaises(ValueError):source_audit(a)
            for cache in c['producers'].values():shutil.rmtree(Path(cache)/'coarse')
            x=a.native(4)
            self.assertFalse(x['coarse_mask'][~x['valid_mask']].any())
            self.assertTrue(np.array_equal(x['coarse_probability'],x['coarse_mask'].float().numpy()))
            self.assertEqual(x['metadata']['mixture_source'],'synthetic_strong')
            with self.assertRaises(ValueError):ProducerMixedCascade(c['producers'],s['test'])
            for index in [-1,len(a)]:
                with self.assertRaises(IndexError):a.native(index)
            with self.assertRaises(ValueError):a.set_epoch(-1)


class ProducerTrainingTests(unittest.TestCase):
    def test_epoch_zero_remains_winner_without_dual_validation_improvement(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);settings,_=fixture(root);settings['training'].update(epochs=4,patience=1)
            save_json(root/'config.json',settings)
            proof=read(root/'source_provenance.json');proof['files']['config.json']=digest(root/'config.json');save_json(root/'source_provenance.json',proof)
            assess=e.assessment
            def flat(*args,**kwargs):
                result=assess(*args,**kwargs)
                for p in ['hrnet','unet2d']:
                    result[p]['refined']['iou']=.7;result[p]['refined']['boundary_iou']=.7
                return result
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)),patch.object(e,'assessment',flat):
                result=e.train(root)
            self.assertEqual(result['best_epoch'],0);self.assertEqual(result['completed_epoch'],1)
            e.verify_training(root)
            warm=torch.load(settings['training']['warm_start'],weights_only=True)
            best=torch.load(root/'training/best_model.pth',weights_only=True)
            for key,value in warm.items():torch.testing.assert_close(value,best[key],rtol=0,atol=0)

    def test_two_producer_selection_and_resume_exactly(self):
        from parcel_mixed import producer_training as e
        with tempfile.TemporaryDirectory() as f:
            roots=[Path(f)/k for k in ['direct','resumed']]
            for root in roots:fixture(root)
            actual=e.optimize_epoch;calls=0
            def interrupted(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:
                    values=list(args);loader=values[1]
                    class OneBatch:
                        dataset=loader.dataset
                        def __len__(self):return len(loader)
                        def __iter__(self):return iter([next(iter(loader))])
                    values[1]=OneBatch()
                    partial,_=actual(*values,**kwargs)
                    self.assertEqual(partial['updates'],1)
                    raise RuntimeError('interrupted epoch')
                return actual(*args,**kwargs)
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)):
                e.train(roots[0])
                with patch.object(e,'optimize_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted epoch'):e.train(roots[1])
                e.train(roots[1])
            a=torch.load(roots[0]/'training/last_checkpoint.pt',weights_only=False)
            b=torch.load(roots[1]/'training/last_checkpoint.pt',weights_only=False)
            for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
            for param,state in a['optimizer']['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,b['optimizer']['state'][param][key],rtol=0,atol=0)
            self.assertEqual(a['scheduler'],b['scheduler']);self.assertEqual(a['scaler'],b['scaler'])
            for key in ['torch','loader']:torch.testing.assert_close(a['rng'][key],b['rng'][key],rtol=0,atol=0)
            self.assertEqual([h['score'] for h in a['history']],[h['score'] for h in b['history']])
            for h in a['history']:
                self.assertEqual(set(h['validation']),{'hrnet','unet2d'})
                expected=np.mean([h['validation'][p]['refined'][m] for p in ['hrnet','unet2d'] for m in ['iou','boundary_iou']])
                self.assertAlmostEqual(h['score'],expected)
                for producer in ['hrnet','unet2d']:
                    from parcel_mixed.campaign import read
                    records=read(roots[0]/f'training/validation_epochs/epoch_{h["epoch"]:02d}/{producer}.json')
                    self.assertEqual([r['patch_id'] for r in records],[3])
                    for key in ['fixed_errors','introduced_errors','changed_valid_pixels']:
                        self.assertEqual(sum(r[key] for r in records),h['validation'][producer]['preservation'][key])
            result=e.verify_training(roots[0]);self.assertFalse(result['test_evaluated'])
            from parcel_mixed.campaign import read
            for epoch in [1,2]:
                audit=read(roots[0]/f'training/source_epochs/epoch_{epoch:02d}.json')
                self.assertEqual(len(audit['records']),10);self.assertEqual(audit['counts']['synthetic_strong'],2)
                self.assertEqual(audit,read(roots[1]/f'training/source_epochs/epoch_{epoch:02d}.json'))

    def test_test_gate_both_outputs_and_tamper_rejection(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.producer_campaign import verify_campaign
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);c,s=fixture(root)
            with self.assertRaisesRegex(ValueError,'train|Train'):e.test(root,'hrnet')
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)):
                e.train(root)
                for producer in ['hrnet','unet2d']:
                    r=e.test(root,producer);self.assertEqual(r['patches'],1)
                    self.assertEqual(r,e.verify_test(root,producer))
                    self.assertFalse(r['independent_outer_test']);self.assertEqual(r['producer'],producer)
            (root/'test/hrnet/evaluation/masks/5.npy').write_bytes(b'changed')
            with self.assertRaises(ValueError):e.verify_test(root,'hrnet')
            target=Path(c['producers']['hrnet'])/'inputs/targets/1.npy';target.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_campaign(root)

    def test_epoch_zero_and_equal_weight_selection(self):
        from parcel_mixed.producer_training import selection_score
        a=dict(hrnet=dict(refined=dict(iou=.9,boundary_iou=.8)),unet2d=dict(refined=dict(iou=.5,boundary_iou=.6)))
        self.assertAlmostEqual(selection_score(a),.7)
        with self.assertRaises(ValueError):selection_score(dict(hrnet=a['hrnet']))
        b=copy.deepcopy(a);b['unet2d']['refined']['iou']=float('nan')
        with self.assertRaises(ValueError):selection_score(b)


class PreparationTests(unittest.TestCase):
    def test_original_hrnet_summary_without_hash_and_current_unet_summary(self):
        from scripts.run_cascade_mixed_producers import producer_checkpoint_hash
        with tempfile.TemporaryDirectory() as f:
            cache = Path(f)
            run = cache / 'training/fold_1'
            run.mkdir(parents=True)
            checkpoint = run / 'best_checkpoint.pt'
            checkpoint.write_bytes(b'original weights')
            save_json(run / 'summary.json', dict(fold=1, best_epoch=21, epochs=100))
            self.assertEqual(producer_checkpoint_hash(cache, 1, 'hrnet'), digest(checkpoint))
            with self.assertRaises(ValueError):
                producer_checkpoint_hash(cache, 1, 'unet2d')
            save_json(run / 'summary.json', dict(fold=1, best_epoch=21, checkpoint_sha256='different'))
            for producer in ['hrnet', 'unet2d']:
                with self.assertRaises(ValueError):
                    producer_checkpoint_hash(cache, 1, producer)

    def test_fold5_files_are_pinned_without_opening_arrays(self):
        from scripts.run_cascade_mixed_producers import pin_inputs
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);c,s=fixture(root);cache=Path(c['producers']['unet2d']);row=s['test'][0];pid=row['patch_id']
            source_row=dict(row,image_sha256=digest(cache/f'inputs/images/{pid}.npy'),target_sha256=digest(cache/f'inputs/targets/{pid}.npy'))
            meta=read(cache/f'coarse/official_out_of_fold/metadata/{pid}.json')
            meta['artifacts_sha256']={k:digest(cache/f'coarse/official_out_of_fold/{k}/{pid}.npy') for k in ['masks','classes','probabilities']}
            with patch('numpy.load',side_effect=AssertionError('Test arrays opened')):
                files=pin_inputs(cache,row,source_row,meta,open_arrays=False)
            self.assertEqual(len(files),6)
            bad={**source_row,'image_sha256':'bad'}
            with self.assertRaises(ValueError):pin_inputs(cache,row,bad,meta,open_arrays=True)

    def test_preflight_rejects_missing_producer_and_nonfinite_extra_updates(self):
        from scripts.run_cascade_mixed_producers import validate_preflight
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);fixture(root)
            p=dict(valid=True,source_sha256=digest(root/'source_provenance.json'),finite=True,warm_start_verified=True,
                sources=['hrnet_oof','unet2d_oof','synthetic_strong'],head_update_l1=.1,extra_band_updates=[.1]*7)
            validate_preflight(root,p)
            for changes in [dict(sources=['unet2d_oof','synthetic_strong']),dict(extra_band_updates=[.1]*6+[float('nan')])]:
                with self.assertRaises(ValueError):validate_preflight(root,{**p,**changes})


if __name__=='__main__':unittest.main()
