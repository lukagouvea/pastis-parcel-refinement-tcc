import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_segrefiner_synthetic_search as pilot_tests
from parcel_hrnet.engine import digest,save_json


class UtaeTransferTests(unittest.TestCase):
    def test_collapse_keeps_hard_labels_and_normalizes_twenty_class_probabilities(self):
        from scripts.evaluate_segrefiner_utae import collapse_utae
        labels=np.array([[0,1],[18,19]],np.uint8)
        probability=np.full((20,2,2),.05,np.float16)
        mask,foreground=collapse_utae(labels,probability)
        np.testing.assert_array_equal(mask,np.array([[0,1],[1,0]],np.uint8))
        np.testing.assert_allclose(foreground,.9,atol=1e-6)
        for invalid in (probability[:3],np.full_like(probability,np.nan),np.zeros_like(probability),-probability):
            with self.assertRaises(ValueError):collapse_utae(labels,invalid)

    def test_only_complete_matching_geographic_fold5_is_accepted(self):
        from scripts.evaluate_segrefiner_utae import validate_metadata
        row=dict(patch_id=10003,fold=5)
        meta=dict(patch_id=10003,geographic_fold=5,checkpoint_fold=1,protocol='official_out_of_fold',normalization_folds=[5])
        validate_metadata(row,meta)
        for field,value in [('patch_id',10004),('geographic_fold',1),('checkpoint_fold',5),('protocol','fixed_checkpoint')]:
            with self.assertRaises(ValueError):validate_metadata(row,{**meta,field:value})

    def test_evaluate_uses_selected_weights_and_exports_paired_results(self):
        from scripts.evaluate_segrefiner_utae import evaluate,verify_outputs
        from parcel_segrefiner import synthetic_search as search
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            pilot_tests.TrainingResumeTests().prepare(root,'adamw',10)
            settings=json.loads((root/'search_config.json').read_text());candidate=search.search_candidates(settings)[0]
            c=search.trial_config(settings,candidate)
            cache=Path(c['coarse_run'])
            rows=json.loads((root/'split_manifest.json').read_text())['val_full']
            rows=[dict(rows[0],fold=5)]
            checkpoint=root/'selected.pth';model=pilot_tests.TinyRefiner(c['initial_checkpoint'],image_channels=10)
            torch.save(model.state_dict(),checkpoint)
            c.update(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),coarse_cache=str(cache),training_performed=False)
            save_json(root/'config.json',c);save_json(root/'rows.json',rows)
            inputs={f'inputs/{kind}/3.npy':digest(cache/f'inputs/{kind}/3.npy') for kind in ('images','targets')}
            save_json(root/'data_provenance.json',dict(files=inputs))
            save_json(root/'source_provenance.json',dict(files={},initial_checkpoint_sha256=digest(c['initial_checkpoint'])))
            with patch.object(search,'SegRefinerLR',pilot_tests.TinyRefiner):result=evaluate(root)
            self.assertEqual(result['patches'],1);self.assertFalse(result['training_performed'])
            self.assertIn('ap50_utae_scores',result);self.assertNotIn('selected_alpha',result['score_comparison'])
            verify_outputs(root);self.assertEqual(evaluate(root),result)
            metric=json.loads((root/'evaluation/metrics.json').read_text());metric['refined']['iou']=.99
            save_json(root/'evaluation/metrics.json',metric)
            with self.assertRaises(ValueError):verify_outputs(root)


if __name__=='__main__':unittest.main()
