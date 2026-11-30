import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import digest, save_json


class SmallHRNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(10,3,1)
    def forward(self, image):
        out = self.conv(image)
        return out, out


class StrictCoarseTests(unittest.TestCase):
    def test_validation_export_uses_only_fold4_and_binds_hrnet123(self):
        from parcel_cascade.strict_coarse import generate_validation_coarses, verify_validation_cache
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root/'original'
            (original/'inputs/images').mkdir(parents=True)
            np.save(original/'inputs/images/4.npy', np.ones((10,8,8), np.float32))
            # No targets, coarse OOF masks or fold5 arrays exist or are needed.
            checkpoint = root/'hrnet.pt'
            torch.save(dict(state_dict=SmallHRNet().state_dict(), epoch=21, producer_fold=1), checkpoint)
            architecture = root/'architecture.py'
            architecture.write_text('# frozen architecture')
            manifest = root/'hrnet_split.json'
            save_json(manifest, dict(folds=dict(train=[1,2,3],val=[4],test=[5]),
                                    normalization=dict(mean=[0.]*10,std=[1.]*10)))
            save_json(root/'source_provenance.json', {})
            save_json(root/'split_manifest.json', dict(val_full=[dict(patch_id=4,fold=4,dates=[20180101])]))
            save_json(root/'config.json', dict(coarse_run=str(original), validation_coarse_run=str(root/'strict'),
                                              training=dict(device='cpu',cpu_threads=1)))
            save_json(root/'validation_hrnet_reference.json', dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                      architecture=str(architecture),architecture_sha256=digest(architecture),manifest=str(manifest),
                      manifest_sha256=digest(manifest),epoch=21))
            with patch('parcel_hrnet.engine.make_model', lambda source:SmallHRNet()):
                generate_validation_coarses(root)
            verify_validation_cache(root)
            mask = np.load(root/'strict/coarse/official_out_of_fold/masks/4.npy')
            probs = np.load(root/'strict/coarse/official_out_of_fold/probabilities/4.npy')
            self.assertTrue(np.array_equal(mask, probs.argmax(0)==1))
            meta = json.loads((root/'strict/coarse/official_out_of_fold/metadata/4.json').read_text())
            self.assertEqual(meta['folds'], dict(train=[1,2,3],val=[4],test=[5]))
            self.assertEqual(meta['usage'], 'validation')
            np.save(root/'strict/coarse/official_out_of_fold/masks/4.npy', 1-mask)
            with self.assertRaises(ValueError): verify_validation_cache(root)


if __name__ == '__main__': unittest.main()
