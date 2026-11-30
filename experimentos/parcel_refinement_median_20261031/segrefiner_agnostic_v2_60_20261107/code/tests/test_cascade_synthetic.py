import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler

from parcel_cascade.data import CascadeDataset
from parcel_cascade.synthetic import BalancedCoarseDataset, synthetic_candidates, verify_completed
from parcel_segrefiner.curriculum import SyntheticCoarseDataset
from parcel_cascade import engine
from parcel_cascade.losses import OUTPUT_NAMES

ROOT=Path(__file__).resolve().parents[1]


def make_cache(root):
    cache=root/'cache'
    for folder in ('inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities'):
        (cache/folder).mkdir(parents=True)
    rows=[]
    for pid,fold in [(1,1),(2,2),(3,4)]:
        rng=np.random.default_rng(pid)
        np.save(cache/f'inputs/images/{pid}.npy',rng.normal(size=(10,32,32)).astype(np.float32))
        target=np.zeros((32,32),np.uint8);target[7:25,7:25]=1;target[:2]=19
        np.save(cache/f'inputs/targets/{pid}.npy',target)
        np.save(cache/f'coarse/official_out_of_fold/masks/{pid}.npy',np.zeros((32,32),np.uint8))
        np.save(cache/f'coarse/official_out_of_fold/probabilities/{pid}.npy',np.zeros((3,32,32),np.float32))
        rows.append(dict(patch_id=pid,fold=fold,dates=[20180101],coarse_area=0))
    return cache,rows


class PoolTests(unittest.TestCase):
    def test_pool_matches_segrefiner_and_repeats_without_extra_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            cache,rows=make_cache(Path(folder))
            for repeats in (1,4,8,16):
                data=BalancedCoarseDataset(cache,rows[:2],'rgb',repeats,exposures_per_patch=16,identity_probability=0)
                data.set_epoch(2)
                reference=SyntheticCoarseDataset(CascadeDataset(cache,rows[:2],'rgb'),repeats,42,0)
                reference.set_epoch(2)
                self.assertEqual(len(data),32)
                for index in range(16):
                    sample=data.native(index)
                    torch.testing.assert_close(sample['coarse_mask'],reference.native(index%repeats)['coarse_mask'])
                    self.assertFalse(sample['coarse_mask'][~sample['valid_mask']].any())
                    self.assertEqual(sample['metadata']['synthetic_replica'],index%repeats)
                batch=data[0]
                self.assertTrue(set(batch['coarse_mask'].unique().tolist())<={-1.,1.})
                self.assertEqual(batch['image'].shape,(3,32,32))
                self.assertEqual(batch['target'].shape,(1,32,32))

    def test_epochs_and_rgb_ten_band_sampling_are_paired(self):
        with tempfile.TemporaryDirectory() as folder:
            cache,rows=make_cache(Path(folder))
            low=BalancedCoarseDataset(cache,rows[:2],'rgb',1,16,identity_probability=0)
            high=BalancedCoarseDataset(cache,rows[:2],'10bands',16,16,identity_probability=0)
            for data in (low,high):data.set_epoch(3)
            torch.testing.assert_close(low.native(0)['coarse_mask'],high.native(0)['coarse_mask'])
            torch.manual_seed(42);a=low[0]
            torch.manual_seed(42);b=high[0]
            torch.testing.assert_close(a['image'],b['image'][[2,1,0]],rtol=0,atol=0)
            for key in ('coarse_mask','target','valid_mask'):torch.testing.assert_close(a[key],b[key])
            first=[high.native(i)['coarse_mask'].numpy().tobytes() for i in range(16)]
            high.set_epoch(4)
            self.assertTrue(any(first[i]!=high.native(i)['coarse_mask'].numpy().tobytes() for i in range(16)))
            high.set_epoch(3)
            for i in range(16):self.assertEqual(first[i],high.native(i)['coarse_mask'].numpy().tobytes())
            def ids(data):
                generator=torch.Generator().manual_seed(42)
                return [int(batch['patch_id'][0]) for batch in DataLoader(data,batch_size=1,sampler=RandomSampler(data,generator=generator))]
            self.assertEqual(ids(low),ids(high))

    def test_real_control_and_invalid_training_folds(self):
        with tempfile.TemporaryDirectory() as folder:
            cache,rows=make_cache(Path(folder))
            control=BalancedCoarseDataset(cache,rows[:2],'rgb',0,16)
            self.assertEqual(len(control),32)
            self.assertFalse(control.native(0)['coarse_mask'].any())
            self.assertFalse(control.native(15)['coarse_mask'].any())
            for bad in (3,32,-1):
                with self.assertRaises(ValueError):BalancedCoarseDataset(cache,rows[:2],'rgb',bad,16)
            with self.assertRaises(ValueError):BalancedCoarseDataset(cache,rows[2:],'rgb',4,16)

    def test_candidate_grid_has_two_real_controls_and_eight_synthetic_trials(self):
        settings=dict(inputs=['rgb','10bands'],coarse_counts=[1,4,8,16],exposures_per_patch=16,include_oof_control=True)
        candidates=synthetic_candidates(settings)
        self.assertEqual(len(candidates),10)
        self.assertEqual(sum(c['coarses_per_patch']==0 for c in candidates),2)
        for mode in settings['inputs']:
            self.assertEqual(sorted(c['coarses_per_patch'] for c in candidates if c['input']==mode),[0,1,4,8,16])
        for bad in [dict(coarse_counts=[0,4]),dict(coarse_counts=[1,3]),dict(inputs=['rgb']),dict(exposures_per_patch=0)]:
            with self.assertRaises(ValueError):synthetic_candidates({**settings,**bad})


class SmallCascade(torch.nn.Module):
    def __init__(self,channels=3):
        super().__init__();self.norm=torch.nn.BatchNorm2d(channels+1);self.conv=torch.nn.Conv2d(channels+1,1,3,padding=1)
    def forward(self,image,coarse):
        value=self.conv(self.norm(torch.cat((image,coarse),1)))
        return {key:value for key in OUTPUT_NAMES}


class SyntheticTrainingTests(unittest.TestCase):
    def prepare(self,root,mode,count):
        cache,rows=make_cache(root)
        initial=root/'initial.pth';torch.save(SmallCascade().state_dict(),initial)
        c=dict(seed=42,device='cpu',amp=False,cpu_threads=1,batch_size=2,learning_rate=.001,weight_decay=0.,milestones=[15,24],
               grad_clip=1.,patience=6,min_delta=1e-4,boundary_tolerance_pixels=2,tensorboard_images=0)
        settings=dict(training=c,pilot_epochs=2,initial_checkpoint=str(initial),coarse_run=str(cache),smoke_test=False,
                      synthetic_ablation=True,inputs=['rgb','10bands'],coarse_counts=[1,4],exposures_per_patch=4,
                      include_oof_control=True,identity_probability=.1,selection_metric='ap50_hrnet')
        (root/'config.json').write_text(json.dumps(settings))
        (root/'source_provenance.json').write_text('{}')
        (root/'split_manifest.json').write_text(json.dumps(dict(train=rows[:2],val_subset=rows[2:],val_full=rows[2:])))
        return next(c for c in synthetic_candidates(settings) if c['input']==mode and c['coarses_per_patch']==count)

    def test_balanced_training_resumes_exactly_and_completed_outputs_are_sealed(self):
        for mode,count in [('rgb',1),('10bands',4),('rgb',0)]:
            with self.subTest(mode=mode,count=count),tempfile.TemporaryDirectory() as folder:
                roots=[Path(folder)/name for name in ('direct','resume')]
                for root in roots:root.mkdir()
                candidate=self.prepare(roots[0],mode,count);other=self.prepare(roots[1],mode,count)
                real=engine.train_epoch;calls=0
                def interrupted(*args,**kwargs):
                    nonlocal calls
                    calls+=1
                    if calls==2:raise RuntimeError('simulated interruption')
                    return real(*args,**kwargs)
                with patch.object(engine,'build_model',lambda checkpoint,mode,device:SmallCascade(3 if mode=='rgb' else 10).to(device)):
                    engine.train_candidate(roots[0],candidate)
                    with patch.object(engine,'train_epoch',interrupted):
                        with self.assertRaisesRegex(RuntimeError,'simulated interruption'):engine.train_candidate(roots[1],other)
                    engine.train_candidate(roots[1],other)
                a=torch.load(roots[0]/'trials'/candidate['name']/'last_checkpoint.pt',weights_only=False)
                b=torch.load(roots[1]/'trials'/candidate['name']/'last_checkpoint.pt',weights_only=False)
                self.assertEqual(a['epoch'],2);self.assertEqual(a['step'],8)
                for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
                run=roots[0]/'trials'/candidate['name'];summary=json.loads((run/'summary.json').read_text())
                self.assertEqual(summary['training_samples_per_epoch'],8)
                self.assertEqual(summary['coarses_per_patch'],count)
                self.assertEqual(summary['optimizer_updates'],8)
                self.assertEqual(summary['skipped_optimizer_steps'],0)
                verify_completed(run,summary)
                altered=copy.deepcopy(summary);altered['full_ap50_hrnet']=.99
                (run/'summary.json').write_text(json.dumps(altered))
                with self.assertRaises(ValueError):verify_completed(run,altered)


class QueueTests(unittest.TestCase):
    def fixture(self,root):
        from scripts.run_cascade_synthetic_counts import save_json,digest
        source=root/'source';source.mkdir();proc=root/'proc';(proc/'101').mkdir(parents=True)
        queue=[dict(name='gpu_preflight'),dict(name='candidate')]
        save_json(source/'queue.json',queue)
        save_json(source/'source_provenance.json',dict(files={'queue.json':digest(source/'queue.json')}))
        import hashlib
        state=dict(status='running',pid=101,stages_sha256=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest(),
                   jobs=[dict(name=row['name'],status='running') for row in queue])
        save_json(source/'pipeline_status.json',state)
        command=b'python\0'+str(source/'code/scripts/run_segrefiner_synthetic_search.py').encode()+b'\0run\0--root\0'+str(source.resolve()).encode()+b'\0'
        (proc/'101/cmdline').write_bytes(command)
        save_json(source/'summary.json',dict(partial=False,test_evaluated=False,results=[dict(candidate=dict(name='candidate'),test_evaluated=False)]))
        return source,proc,state,digest(source/'source_provenance.json'),digest(source/'queue.json')

    def test_waits_for_controller_exit_and_rejects_changed_or_failed_dependency(self):
        from scripts.run_cascade_synthetic_counts import dependency_ready,save_json
        with tempfile.TemporaryDirectory() as folder:
            source,proc,state,proof,queue=self.fixture(Path(folder))
            self.assertFalse(dependency_ready(source,proof,queue,proc))
            state['status']='completed'
            for job in state['jobs']:job['status']='completed'
            save_json(source/'pipeline_status.json',state)
            self.assertFalse(dependency_ready(source,proof,queue,proc))
            (proc/'101/cmdline').unlink()
            self.assertTrue(dependency_ready(source,proof,queue,proc))
            state['status']='failed';save_json(source/'pipeline_status.json',state)
            with self.assertRaises(RuntimeError):dependency_ready(source,proof,queue,proc)
            state['status']='completed';save_json(source/'pipeline_status.json',state)
            (source/'queue.json').write_text('[]')
            with self.assertRaises(ValueError):dependency_ready(source,proof,queue,proc)

    def test_wait_controller_import_does_not_load_torch(self):
        result=subprocess.run([sys.executable,'-c',
            'import sys; import scripts.run_cascade_synthetic_counts; assert "torch" not in sys.modules'],
            cwd=ROOT,capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_gpu_certificate_rejects_nonfinite_parameter_updates(self):
        from scripts.run_cascade_synthetic_counts import save_json,digest,validate_preflight,publish_preflight
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);initial=root/'initial.pth';initial.write_bytes(b'weights')
            settings=dict(inputs=['rgb','10bands'],coarse_counts=[1,4],exposures_per_patch=4,include_oof_control=True,initial_checkpoint=str(initial))
            save_json(root/'config.json',settings);save_json(root/'source_provenance.json',{})
            certificate=dict(valid=True,source_provenance_sha256=digest(root/'source_provenance.json'),
                             initial_checkpoint_sha256=digest(initial),candidates=synthetic_candidates(settings),rgb_ten_band_equivalent=True,
                             results={mode:dict(finite=True,parameter_update_l1=.1,extra_band_updates=[.1]*7 if mode=='10bands' else []) for mode in settings['inputs']})
            save_json(root/'gpu_preflight.json',certificate);validate_preflight(root)
            certificate['results']['rgb']['parameter_update_l1']=float('nan')
            save_json(root/'gpu_preflight.json',certificate)
            with self.assertRaises(ValueError):validate_preflight(root)
            save_json(root/'gpu_preflight.json',dict(valid=False))
            with self.assertRaises(ValueError):publish_preflight(root,certificate)
            self.assertFalse(json.loads((root/'gpu_preflight.json').read_text())['valid'])


if __name__=='__main__':unittest.main()
