from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from parcel_hrnet.engine import digest,save_json
from test_mixed_producers import fixture
from test_cascade_agnostic import TinyCascade


class CrossValidationTests(unittest.TestCase):
    def test_official_rotations_disjoint_and_all_test_folds_once(self):
        from parcel_cascade.folds import fold_spec
        from parcel_cascade.agnostic import validate_splits
        tests=[]
        for split in range(1,6):
            spec=fold_spec(split);tests+=spec['test']
            rows={k:[dict(patch_id=f,fold=f) for f in v] for k,v in spec.items()}
            validate_splits(rows,split)
            bad={**rows,'test':rows['val']}
            with self.assertRaises(ValueError):validate_splits(bad,split)
        self.assertEqual(sorted(tests),[1,2,3,4,5])
        for split in [0,6,True,'2']:
            with self.assertRaises(ValueError):fold_spec(split)

    def test_rotated_mixed_training_tests_use_declared_folds(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);settings,splits=fixture(root)
            remap={1:2,2:3,3:4,4:5,5:1}
            for rows in splits.values():
                for row in rows:row['fold']=remap[row['fold']]
            save_json(root/'split_manifest.json',splits)
            settings['training'].update(split_id=2,loss='bce_edge')
            save_json(root/'config.json',settings)
            proof=read(root/'source_provenance.json')
            for n in ['split_manifest.json','config.json']:proof['files'][n]=digest(root/n)
            save_json(root/'source_provenance.json',proof)
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)):
                result=e.train(root)
                for producer in ['hrnet','unet2d']:
                    out=e.test(root,producer)
                    self.assertEqual(out['evaluation_fold'],1)
                    self.assertEqual(out['checkpoint_sha256'],result['best_checkpoint_sha256'])
            self.assertEqual(e.real_dataset(root,'val','hrnet').rows[0]['fold'],5)
            e.verify_training(root)

    def test_cv_queue_does_not_train_reused_split_and_orders_dependencies(self):
        from scripts.run_cascade_cross_validation import build_queue
        q=build_queue(Path('/tmp/cv'))
        names=[s['name'] for s in q]
        for split in range(2,6):
            prefix=f'split_{split}_'
            self.assertLess(names.index(prefix+'synthetic_train'),names.index(prefix+'mixed_prepare'))
            self.assertLess(names.index(prefix+'mixed_prepare'),names.index(prefix+'mixed_run'))
        self.assertFalse(any(n.startswith('split_1_') for n in names))
        self.assertEqual(names[-1],'summary')

    def test_synthetic_banks_and_training_rotate_all_remaining_splits(self):
        import shutil
        from parcel_cascade import agnostic as a
        from parcel_segrefiner.synthetic_v2_data import prepare_banks
        from test_cascade_agnostic import fixture as synthetic_fixture
        for split in range(2,6):
            with self.subTest(split=split),tempfile.TemporaryDirectory() as f:
                root=Path(f);c,rows=synthetic_fixture(root)
                from parcel_cascade.folds import fold_spec
                spec=fold_spec(split);mapping={old:new for old,new in zip([1,2,3,4,5],spec['train']+spec['val']+spec['test'])}
                for group in rows.values():
                    for row in group:row['fold']=mapping[row['fold']]
                settings=a.read(root/'config.json');settings['base_config']['split_id']=split
                save_json(root/'config.json',settings);save_json(root/'split_manifest.json',rows)
                for name in ['validation_bank','stress_bank']:shutil.rmtree(root/name)
                prepare_banks(root)
                proof=a.read(root/'source_provenance.json')
                proof['files'].update({str(p.relative_to(root)):digest(p) for folder in ['validation_bank','stress_bank'] for p in (root/folder).rglob('*') if p.is_file()})
                for name in ['config.json','split_manifest.json']:proof['files'][name]=digest(root/name)
                save_json(root/'source_provenance.json',proof)
                with patch('parcel_cascade.agnostic.build_model',lambda p,m,d:TinyCascade().to(d)):
                    result=a.train(root)
                self.assertEqual(result['completed_epoch'],2)
                self.assertEqual(a.FixedSyntheticCascade(root).native(0)['metadata']['geographic_fold'],spec['val'][0])
                a.verify_training(root)

    def test_mismatched_synthetic_split_cannot_warm_start(self):
        from scripts.run_cascade_mixed_producers import initialization_settings
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);(root/'training').mkdir()
            save_json(root/'training/config.json',dict(split_id=2))
            with patch('parcel_cascade.agnostic.verify_training',return_value=dict(best_epoch=43,completed_epoch=60)):
                with self.assertRaises(ValueError):initialization_settings(dict(cascade_source=str(root),split_id=3))

    def test_aggregate_means_and_unique_test_coverage(self):
        from scripts.run_cascade_cross_validation import aggregate_results
        from parcel_cascade.folds import fold_spec
        cases={}
        rows=[dict(patch_id=i,fold=i) for i in range(1,6)]
        for split in range(1,6):
            pid=fold_spec(split)['test'][0]
            metrics={side:{k:split/10+delta for k in ['iou','boundary_iou','precision','recall','ap','ar']} for side,delta in [('coarse',0),('refined',.01)]}
            cases[split]=dict(patch_ids=[pid],tests={p:dict(patches=1,evaluation_fold=pid,metrics=metrics) for p in ['hrnet','unet2d']})
        value=aggregate_results(cases,rows)
        self.assertAlmostEqual(value['hrnet']['coarse']['ap']['mean'],.3)
        self.assertAlmostEqual(value['unet2d']['paired_gains']['iou']['mean'],.01)
        cases[2]['patch_ids']=cases[1]['patch_ids']
        with self.assertRaises(ValueError):aggregate_results(cases,rows)

    def test_legacy_split_without_case_level_report_keeps_required_seals(self):
        from scripts.run_cascade_cross_validation import pin_reused_artifacts
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);reference=root/'reference';source=root/'synthetic'
            for p in [reference/'source_provenance.json',reference/'training/completion.json',reference/'training/best_model.pth',
                      source/'training/completion.json',source/'training/best_model.pth',
                      reference/'test/hrnet/completion.json',reference/'test/unet2d/completion.json']:
                p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
            proof=pin_reused_artifacts(reference,source)
            self.assertEqual(len(proof),7)
            self.assertIn(str(reference/'training/best_model.pth'),proof)
            (reference/'test/unet2d/completion.json').unlink()
            with self.assertRaises(FileNotFoundError):pin_reused_artifacts(reference,source)


if __name__=='__main__':unittest.main()
