"""Integration checks: producer-free loaders, fixed banks and opt-in training."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_segrefiner_agnostic as agnostic_tests
from test_segrefiner_synthetic_search import TinyRefiner
from parcel_hrnet.engine import save_json,digest
from parcel_segrefiner import agnostic as a
from parcel_segrefiner.synthetic_v2 import VERSION,policy
from parcel_segrefiner.synthetic_v2_data import SyntheticV2Dataset,prepare_banks,validation_dataset


class SyntheticV2IntegrationTests(unittest.TestCase):
    def fixture(self,root):
        config,splits=agnostic_tests.AgnosticTests().fixture(root)
        config['base_config'].update(synthetic_generator=VERSION,synthetic_policy=policy(),synthetic_identity_probability=.05)
        config.update(validation_identity_probability=.05,stress_seed=1733)
        save_json(root/'config.json',config);shutil.rmtree(root/'validation_bank')
        prepare_banks(root)
        proof=json.loads((root/'source_provenance.json').read_text())
        proof['files']={str(p.relative_to(root)):digest(p) for name in ('validation_bank','stress_bank') for p in (root/name).rglob('*') if p.is_file()}
        proof['files'].update({'config.json':digest(root/'config.json'),'split_manifest.json':digest(root/'split_manifest.json')})
        save_json(root/'source_provenance.json',proof)
        return config,splits

    def test_training_and_two_fixed_banks_work_with_no_producer_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,splits=self.fixture(root)
            self.assertFalse((Path(config['base_config']['coarse_run'])/'coarse').exists())
            data=a.training_dataset(root,config['base_config']);self.assertIsInstance(data,SyntheticV2Dataset)
            data.set_epoch(3);sample=data.native(0)
            self.assertEqual(sample['metadata']['synthetic_generator'],VERSION)
            for domain in ('primary','stress'):
                dataset=validation_dataset(root,domain);first=dataset.native(0);again=dataset.native(0)
                torch.testing.assert_close(first['coarse_mask'],again['coarse_mask'])
                self.assertEqual(first['metadata']['geographic_fold'],4)
                self.assertEqual(first['metadata']['synthetic_v2']['domain'],domain)
                with self.assertRaises(ValueError):dataset.set_epoch(1)
            main=a.validation_dataset(root)
            self.assertEqual(main.native(0)['metadata']['synthetic_v2']['domain'],'primary')
            from scripts.run_segrefiner_agnostic import preflight_loader
            batch=next(iter(preflight_loader(root,config['base_config'],splits['train'])))
            self.assertEqual(batch['image'].shape[1],10)
            self.assertTrue(torch.isfinite(batch['image']).all())
            forbidden=a.base_dataset(root,splits['val'])
            with self.assertRaises(ValueError):SyntheticV2Dataset(forbidden,42)
            contaminated=a.base_dataset(root,splits['train']);contaminated.load_coarse=True
            with self.assertRaises(ValueError):SyntheticV2Dataset(contaminated,42)

    def test_banks_detect_corruption_policy_changes_and_unknown_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,_=self.fixture(root)
            prepare_banks(root)
            bank=root/'stress_bank';p=next((bank/'masks').glob('*.npy'));np.save(p,np.zeros((8,8),np.uint8))
            with self.assertRaises(ValueError):prepare_banks(root)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,_=self.fixture(root)
            config['base_config']['synthetic_policy']['max_attempts']=99;save_json(root/'config.json',config)
            with self.assertRaises(ValueError):a.case_config(root,'early_stop')
            config['base_config']['synthetic_generator']='typo';save_json(root/'config.json',config)
            with self.assertRaises(ValueError):a.case_config(root,'early_stop')

    def test_native_validation_rejects_bad_metadata_instead_of_using_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            meta=next((root/'validation_bank/metadata').glob('*.json'));d=json.loads(meta.read_text())
            d['synthetic_v2']['domain']='stress';save_json(meta,d)
            with self.assertRaises(ValueError):validation_dataset(root,'primary')

    def test_v2_training_resumes_exactly_and_stress_does_not_enter_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root);real=a.train_epoch
            def interrupted(*args,**kwargs):
                if args[6]==2:raise RuntimeError('interrupted')
                return real(*args,**kwargs)
            with patch.object(a,'SegRefinerLR',TinyRefiner):
                with patch.object(a,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted'):a.train_case(root,'long_60')
                result=a.train_case(root,'long_60')
                other=root/'direct';other.mkdir();self.fixture(other);a.train_case(other,'long_60')
            resumed=torch.load(root/'trials/long_60/last_checkpoint.pt',weights_only=False)
            direct=torch.load(other/'trials/long_60/last_checkpoint.pt',weights_only=False)
            for name,value in resumed['model'].items():torch.testing.assert_close(value,direct['model'][name],rtol=0,atol=0)
            self.assertEqual([r['score'] for r in resumed['history']],[r['score'] for r in direct['history']])
            self.assertFalse(result['stress_used_for_selection'])
            self.assertIn('stress_validation',result)
            self.assertEqual(result['selection_score'],a.geometry_score(result['synthetic_validation']))
            self.assertTrue((root/'trials/long_60/validation_stress/metrics.json').exists())
            self.assertFalse((root/'test').exists())
            a.verify_case(root,'long_60')
            metric=root/'trials/long_60/validation_stress/metrics.json';metric.write_text('{}')
            with self.assertRaises(ValueError):a.verify_case(root,'long_60')


if __name__=='__main__':unittest.main()
