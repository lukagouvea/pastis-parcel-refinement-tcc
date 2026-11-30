import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import digest, save_json
from test_cascade_agnostic import fixture, TinyCascade


def edge_fixture(root):
    c, splits = fixture(root)
    c['loss'] = 'bce_edge'
    settings = json.loads((root / 'config.json').read_text())
    settings['base_config'] = c
    settings['artifacts'] = True
    save_json(root / 'config.json', settings)
    proof = json.loads((root / 'source_provenance.json').read_text())
    proof['files']['config.json'] = digest(root / 'config.json')
    save_json(root / 'source_provenance.json', proof)
    return c, splits


def test_coarses(cache, ids):
    files = {}
    for pid in ids:
        target = np.load(cache / f'inputs/targets/{pid}.npy')
        mask = np.roll(target == 1, 2, axis=1).astype(np.uint8)
        for kind, value in [('masks', mask), ('probabilities', np.stack((1-mask, mask, np.zeros_like(mask))).astype(np.float32))]:
            relative = f'coarse/official_out_of_fold/{kind}/{pid}.npy'
            path = cache / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, value)
            files[relative] = digest(path)
    return dict(files=files)


class SyntheticEdgeTests(unittest.TestCase):
    def test_edge_is_used_in_synthetic_training_validation_and_both_tests(self):
        from parcel_cascade import agnostic as trainer
        from scripts import run_cascade_agnostic as runner
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, _ = edge_fixture(root)
            cache = Path(c['coarse_run'])
            with patch.object(trainer, 'build_model', lambda p, m, d: TinyCascade().to(d)):
                result = trainer.train(root)
                self.assertEqual(result['loss'], 'bce_edge')
                self.assertIn('edge', result['synthetic_validation']['loss_components'])
                history = json.loads((root / 'training/history.json').read_text())
                self.assertTrue(all('edge' in h['optimization']['loss_components'] for h in history[1:]))
                proof = test_coarses(cache, [5])
                with patch.object(runner, 'audit_test_reference', return_value=(cache, proof)):
                    for producer in ['HRNet', 'U-Net2D']:
                        value = runner.evaluate_producer(root, producer)
                        self.assertEqual(value['loss'], 'bce_edge')
                        self.assertIn('edge', value['metrics']['loss_components'])

    def test_preflight_rejects_wrong_loss(self):
        from scripts.run_cascade_agnostic import validate_preflight
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            edge_fixture(root)
            proof = dict(valid=True, finite=True, source_provenance_sha256=digest(root / 'source_provenance.json'),
                         producer_predictions_accessed=False, head_update_l1=.1, extra_band_updates=[.1]*7, loss='bce')
            with self.assertRaises(ValueError):
                validate_preflight(root, proof)

    def test_queue_includes_artifacts_before_final_summary(self):
        from scripts.run_cascade_agnostic import build_queue
        root = Path('/tmp/synthetic-edge')
        old = [v['name'] for v in build_queue(root)]
        new = [v['name'] for v in build_queue(root, artifacts=True)]
        self.assertEqual(old, ['preflight', 'train', 'hrnet', 'unet2d', 'summary'])
        self.assertEqual(new, ['preflight', 'train', 'hrnet', 'unet2d', 'artifacts', 'summary'])

    def test_artifacts_cannot_open_test_predictions_before_training(self):
        from scripts.cascade_synthetic_artifacts import generate_artifacts
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            edge_fixture(root)
            with patch('scripts.run_cascade_agnostic.verify_evaluation', side_effect=AssertionError('test touched')):
                with self.assertRaisesRegex(ValueError, 'Completed|completed'):
                    generate_artifacts(root)

    def test_complete_tiny_pipeline_generates_reproducible_visuals_and_rejects_tampering(self):
        from parcel_cascade import agnostic as trainer
        from scripts import run_cascade_agnostic as runner
        from scripts.cascade_synthetic_artifacts import generate_artifacts, verify_artifacts
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, splits = edge_fixture(root)
            cache = Path(c['coarse_run'])
            for pid in [6, 7, 8]:
                for kind in ['images', 'targets']:
                    shutil.copy2(cache / f'inputs/{kind}/5.npy', cache / f'inputs/{kind}/{pid}.npy')
            splits['test'] = [dict(patch_id=pid, fold=5, dates=[20180101]) for pid in [5, 6, 7, 8]]
            save_json(root / 'split_manifest.json', splits)
            save_json(root / 'test_data_provenance.json', dict(files={
                f'inputs/{kind}/{pid}.npy': digest(cache / f'inputs/{kind}/{pid}.npy')
                for pid in [5, 6, 7, 8] for kind in ['images', 'targets']}))
            proof = json.loads((root / 'source_provenance.json').read_text())
            for name in ['split_manifest.json', 'test_data_provenance.json']:
                proof['files'][name] = digest(root / name)
            templates = root / 'code/artifact_templates'
            runner.freeze_artifact_templates(root)
            self.assertNotIn('80% coarses reais', (templates / 'panel.py').read_text())
            for target in ['panel.py', 'metrics.py']:
                proof['files']['code/artifact_templates/' + target] = digest(templates / target)
            save_json(root / 'source_provenance.json', proof)
            with patch.object(trainer, 'build_model', lambda p, m, d: TinyCascade().to(d)):
                trainer.train(root)
                with patch.object(runner, 'audit_test_reference', return_value=(cache, test_coarses(cache, [5, 6, 7, 8]))):
                    for producer in ['HRNet', 'U-Net2D']:
                        runner.evaluate_producer(root, producer)
            result = generate_artifacts(root)
            self.assertEqual(result['patch_ids'], [5, 6, 7, 8])
            self.assertEqual(verify_artifacts(root), result)
            for name in ['painel_completo.png', 'painel_ampliado.png', 'tabela_metricas.png', 'paineis_e_metricas.pdf']:
                self.assertGreater((root / 'visuals' / name).stat().st_size, 1000)
            runner.summarize(root)
            self.assertIn('visuals/paineis_e_metricas.pdf', (root / 'README.md').read_text())
            qa_directory = os.environ.get('SYNTHETIC_EDGE_QA_DIR')
            if qa_directory:
                shutil.copytree(root / 'visuals', qa_directory, dirs_exist_ok=True)
            (root / 'visuals/tabela_metricas.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                runner.verify(root)


if __name__ == '__main__':
    unittest.main()
