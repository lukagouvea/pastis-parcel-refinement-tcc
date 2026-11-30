import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_cascade.losses import CascadeLoss,OUTPUT_NAMES
from parcel_hrnet.engine import save_json,digest
from test_cascade_agnostic import TinyCascade
from test_mixed_refiners import fixture as mixed_fixture


class PreservationLossTests(unittest.TestCase):
    def outputs(self,values):
        return {k:torch.tensor(values,dtype=torch.float32).reshape(1,1,1,-1).clone().requires_grad_() for k in OUTPUT_NAMES}

    def test_zero_lambda_is_exact_original_bce_and_gradients(self):
        from parcel_cascade.preservation import PreservationLoss
        a=self.outputs([1.,-1.,.2,-.3]);b=self.outputs([1.,-1.,.2,-.3])
        target=torch.tensor([[[[1.,0.,1.,0.]]]]);valid=torch.ones_like(target,dtype=torch.bool);coarse=target*2-1
        old,_=CascadeLoss('bce')(a,target,valid);new,_=PreservationLoss(0)(b,target,valid,coarse)
        torch.testing.assert_close(old,new,rtol=0,atol=0);old.backward();new.backward()
        for k in OUTPUT_NAMES:torch.testing.assert_close(a[k].grad,b[k].grad,rtol=0,atol=0)

    def test_penalty_only_targets_originally_correct_pixels_and_final_head(self):
        from parcel_cascade.preservation import PreservationLoss
        a=self.outputs([-1.,1.,-3.,3.]);b=self.outputs([-1.,1.,-3.,3.])
        target=torch.tensor([[[[1.,0.,1.,0.]]]]);valid=torch.ones_like(target,dtype=torch.bool)
        coarse=torch.tensor([[[[1.,-1.,-1.,1.]]]])
        old,_=PreservationLoss(0)(a,target,valid,coarse);new,parts=PreservationLoss(1)(b,target,valid,coarse)
        self.assertAlmostEqual(float(new-old),1.25,places=6);self.assertEqual(parts['preserve_pixels'],2)
        old.backward();new.backward()
        torch.testing.assert_close(b['out_224'].grad-a['out_224'].grad,torch.tensor([[[[-.5,.5,0.,0.]]]]),rtol=0,atol=0)
        for k in OUTPUT_NAMES[1:]:torch.testing.assert_close(a[k].grad,b[k].grad,rtol=0,atol=0)
        safe=self.outputs([1.,-1.,-3.,3.]);_,p=PreservationLoss(2)(safe,target,valid,coarse)
        self.assertEqual(p['preservation_penalty'],0.)

    def test_void_empty_region_and_invalid_settings(self):
        from parcel_cascade.preservation import PreservationLoss
        out=self.outputs([1000.,-1000.]);target=torch.tensor([[[[1.,0.]]]]);coarse=target*2-1
        value,parts=PreservationLoss(1)(out,target,torch.zeros_like(target,dtype=torch.bool),coarse)
        self.assertEqual(float(value),0);value.backward()
        for k in OUTPUT_NAMES:self.assertEqual(float(out[k].grad.abs().sum()),0.)
        out=self.outputs([1.,-1.]);_,p=PreservationLoss(1)(out,target,torch.ones_like(target,dtype=torch.bool),-coarse)
        self.assertEqual(p['preserve_pixels'],0);self.assertEqual(p['preservation_penalty'],0.)
        for weight in [-1.,float('nan')]:
            with self.assertRaises(ValueError):PreservationLoss(weight)
        with self.assertRaises(ValueError):PreservationLoss(1)(out,target,torch.ones_like(target,dtype=torch.bool),torch.zeros_like(coarse))


class SelectionTests(unittest.TestCase):
    def baseline(self):
        return dict(refined=dict(iou=.7,boundary_iou=.73,ap=.33),preservation=dict(fixed_errors=100,introduced_errors=50))
    def test_transition_counts_and_identity_cannot_win(self):
        from parcel_cascade.preservation import transition_counts,eligible,rank
        c=np.array([[1,0,1,0,1]],bool);r=~c;target=np.array([[0,1,1,0,19]])
        p=transition_counts(c,r,target)
        self.assertEqual(p['changed_valid_pixels'],4);self.assertEqual(p['fixed_errors'],2);self.assertEqual(p['introduced_errors'],2)
        same=transition_counts(c,c,target);self.assertIsNone(same['harmful_edit_fraction'])
        base=self.baseline();copying=dict(refined=dict(iou=.65,boundary_iou=.7,ap=.3),preservation=same)
        self.assertFalse(eligible(copying,base,.9));self.assertIsNone(rank(copying,base,.9))

    def test_constraints_and_minimum_harm_ranking(self):
        from parcel_cascade.preservation import eligible,rank,pick
        base=self.baseline();a=copy.deepcopy(base);a['preservation']=dict(fixed_errors=95,introduced_errors=35)
        b=copy.deepcopy(base);b['preservation']=dict(fixed_errors=100,introduced_errors=40)
        self.assertTrue(eligible(a,base,.9));self.assertGreater(rank(a,base,.9),rank(b,base,.9))
        for metric in ['iou','boundary_iou','ap']:
            bad=copy.deepcopy(a);bad['refined'][metric]-=.0001;self.assertFalse(eligible(bad,base,.9))
        bad=copy.deepcopy(a);bad['preservation']['fixed_errors']=89;self.assertFalse(eligible(bad,base,.9))
        self.assertEqual(pick([dict(name='a',epoch=1,metrics=a)],base,.9)['name'],'a')
        self.assertEqual(pick([dict(name='bad',epoch=1,metrics=bad)],base,.9)['name'],'baseline')


def fixture(root):
    old,splits=mixed_fixture(root);c=old['models']['cascade']
    c.update(epochs=2,patience=6,learning_rate=.001)
    settings=dict(base_config=c,cases=[dict(name='control',weight=0.),dict(name='preserve_1',weight=1.)],
        margin=.25,retention=.9,existing_oof_authorized=True,indirect_test_fold_dependency=True,independent_outer_test=False,coarse_run=c['coarse_run'])
    save_json(root/'config.json',settings)
    save_json(root/'source_provenance.json',dict(files={n:digest(root/n) for n in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json']},
        initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start'])))
    return settings


class TrainingTests(unittest.TestCase):
    def test_preflight_requires_exact_control_and_seven_band_updates(self):
        from scripts.run_cascade_preservation import validate_preflight
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);fixture(root)
            proof=dict(valid=True,finite=True,zero_lambda_exact_bce=True,warm_start_verified=True,
                source_sha256=digest(root/'source_provenance.json'),head_update_l1=.1,extra_band_updates=[.1]*7,
                sources=['unet2d_oof','synthetic_strong'])
            validate_preflight(root,proof)
            proof['zero_lambda_exact_bce']=False
            with self.assertRaises(ValueError):validate_preflight(root,proof)
            proof['zero_lambda_exact_bce']=True;proof['extra_band_updates'][2]=0.
            with self.assertRaises(ValueError):validate_preflight(root,proof)

    def test_baseline_fallback_stops_early_and_reuses_only_cached_test(self):
        from parcel_cascade import preservation_training as e
        from parcel_mixed.campaign import seal_outputs
        from scripts import run_cascade_preservation as runner
        class CopyCoarse(TinyCascade):
            def forward(self,image,coarse):
                value=coarse*8+self.conv.weight.sum()*0
                return {k:value for k in OUTPUT_NAMES}
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);settings=fixture(root);settings['base_config'].update(epochs=6,patience=3)
            old=root/'old_source';old.mkdir();save_json(old/'source_provenance.json',{})
            settings['source_run']=str(old);save_json(root/'config.json',settings)
            proof=json.loads((root/'source_provenance.json').read_text());proof['files']['config.json']=digest(root/'config.json');save_json(root/'source_provenance.json',proof)
            with self.assertRaisesRegex(ValueError,'All trials'):runner.test(root)
            with patch.object(e,'build_model',lambda path,mode,device:CopyCoarse().to(device)):
                base=e.baseline(root)
                for name in ['control','preserve_1']:
                    result=e.train_case(root,name);self.assertEqual(result['completed_epoch'],3);self.assertEqual(result['best_epoch'],0)
            selected=e.select(root);self.assertEqual(selected['name'],'baseline')
            prior=old/'test/cascade';prior.mkdir(parents=True)
            metrics={**base,'confidence_diagnostics':dict(changed_valid_pixels=base['preservation']['changed_valid_pixels'])}
            save_json(prior/'summary.json',dict(metrics=metrics,checkpoint_sha256=selected['checkpoint_sha256'],primary_ap50_own=base['refined']['ap'],auxiliary_ap50_unet2d=base['refined']['ap']))
            seal_outputs(prior,old,extras=['summary.json'])
            save_json(root/'baseline_test_reference.json',dict(source=str(prior),summary_sha256=digest(prior/'summary.json'),completion_sha256=digest(prior/'completion.json')))
            with patch.object(e,'components',side_effect=AssertionError('No new inference on fallback')):
                final=runner.test(root)
            self.assertFalse(final['new_test_inference']);self.assertEqual(final['mode'],'baseline_reused')

    def test_full_epoch_state_resume_and_audit_seals(self):
        from parcel_cascade import preservation_training as e
        with tempfile.TemporaryDirectory() as f:
            direct,resume=[Path(f)/n for n in ['direct','resume']]
            for root in [direct,resume]:fixture(root)
            real=e.optimize_epoch;calls=0
            def interrupted(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError('interrupted epoch2')
                return real(*args,**kwargs)
            with patch.object(e,'build_model',lambda path,mode,device:TinyCascade().to(device)):
                e.baseline(direct);e.baseline(resume)
                e.train_case(direct,'preserve_1')
                with patch.object(e,'optimize_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted'):e.train_case(resume,'preserve_1')
                e.train_case(resume,'preserve_1')
            a=torch.load(direct/'trials/preserve_1/last_checkpoint.pt',weights_only=False)
            b=torch.load(resume/'trials/preserve_1/last_checkpoint.pt',weights_only=False)
            self.assertEqual(a['step'],10)
            for k,v in a['model'].items():torch.testing.assert_close(v,b['model'][k],rtol=0,atol=0)
            self.assertEqual(a['scheduler'],b['scheduler']);self.assertEqual(a['scaler'],b['scaler'])
            for key in ['torch','loader']:torch.testing.assert_close(a['rng'][key],b['rng'][key],rtol=0,atol=0)
            for param,state in a['optimizer']['state'].items():
                for k,v in state.items():torch.testing.assert_close(v,b['optimizer']['state'][param][k],rtol=0,atol=0)
            for epoch in [1,2]:
                p=direct/f'trials/preserve_1/synthetic_epochs/epoch_{epoch:02d}.json'
                self.assertEqual({r['patch_id'] for r in json.loads(p.read_text())['records']},{1,2})
                records=json.loads((direct/f'trials/preserve_1/epochs/epoch_{epoch:02d}/per_patch.json').read_text())
                for record in records:
                    for side in ['coarse','refined']:
                        self.assertTrue({'tp','fp','fn','iou','boundary_iou','ap','ar'}<=record[side].keys())
            e.verify_case(direct,'preserve_1')
            (direct/'trials/preserve_1/best_model.pth').write_bytes(b'bad')
            with self.assertRaises(ValueError):e.verify_case(direct,'preserve_1')

    def test_gt_does_not_filter_inference_and_wrong_fold_is_rejected(self):
        from parcel_cascade.preservation import evaluate,PreservationLoss
        from parcel_cascade.data import CascadeDataset
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);settings=fixture(root);c=settings['base_config'];rows=json.loads((root/'split_manifest.json').read_text())['val']
            data=CascadeDataset(c['coarse_run'],rows,'10bands');torch.manual_seed(12);model=TinyCascade()
            evaluate(model,data,PreservationLoss(1),c,output=root/'a')
            target=Path(c['coarse_run'])/'inputs/targets/3.npy';np.save(target,np.zeros((32,32),np.uint8))
            evaluate(model,data,PreservationLoss(1),c,output=root/'b')
            np.testing.assert_array_equal(np.load(root/'a/masks/3.npy'),np.load(root/'b/masks/3.npy'))
            with self.assertRaises(ValueError):evaluate(model,data,PreservationLoss(1),c,expected_fold=5)

    def test_final_selection_blocks_incomplete_trials_and_source_tampering(self):
        from parcel_cascade import preservation_training as e
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);fixture(root)
            with self.assertRaisesRegex(ValueError,'all|All|complete'):e.select(root)
            with patch.object(e,'build_model',lambda path,mode,device:TinyCascade().to(device)):
                e.baseline(root)
                for name in ['control','preserve_1']:e.train_case(root,name)
            chosen=e.select(root);self.assertIn(chosen['name'],['baseline','control','preserve_1'])
            (root/'config.json').write_text('{}')
            with self.assertRaises(ValueError):e.verify_campaign(root)


if __name__=='__main__':unittest.main()
