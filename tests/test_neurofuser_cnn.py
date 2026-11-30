"""Catch wrong architecture, non-held-out exports and tampered producer provenance."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from parcel_unet2d.engine import make_model,train_fold,evaluate_fold
from parcel_hrnet.engine import digest,save_json
from tests import test_parcel_unet2d


class NeuroFuserTests(unittest.TestCase):
    def test_factory_uses_native_cnn_and_all_ten_bands_receive_gradients(self):
        torch.set_num_threads(1)
        model=make_model(dict(model='neurofuser_basic_cnn',latent_dim=16))
        self.assertEqual(type(model).__name__,'NeuroFuserBasicCNN')
        image=torch.randn(2,10,32,32,requires_grad=True)
        out=model(image)
        self.assertEqual(tuple(out.shape),(2,3,32,32))
        torch.nn.functional.cross_entropy(out,torch.randint(0,3,(2,32,32))).backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertTrue((image.grad.abs().sum((0,2,3))>0).all())

    def test_training_exports_only_fold5_with_correct_identity_and_detects_tampering(self):
        from parcel_neurofixer.campaign import audit_export
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=test_parcel_unet2d.ParcelUNetTests().fixture(root,1)
            c.update(model='neurofuser_basic_cnn',latent_dim=16)
            save_json(root/'config.json',c)
            train_fold(root,c,1);evaluate_fold(root,c,1)
            self.assertEqual(audit_export(root,c)['patches'],1)
            metadata=root/'coarse/official_out_of_fold/metadata/5.json'
            value=json.loads(metadata.read_text())
            self.assertEqual(value['model'],'neurofuser_basic_cnn')
            self.assertEqual(value['folds'],dict(train=[1,2,3],val=[4],test=[5]))
            value['folds']['train'].append(5);save_json(metadata,value)
            with self.assertRaises(ValueError):audit_export(root,c)

    def test_unsafe_refiner_is_rejected_before_loading_weights(self):
        from parcel_neurofixer.campaign import validate_refiner_reference
        for reference in [None,dict(indirect_test_fold_dependency=True),dict(train_folds=[1,2,3,5],val_folds=[4],indirect_test_fold_dependency=False)]:
            with self.assertRaises(ValueError):validate_refiner_reference(reference)

    def test_explicitly_accepted_indirect_dependency_never_allows_direct_fold5_training(self):
        from parcel_neurofixer.campaign import validate_refiner_reference
        reference=dict(train_folds=[1,2,3],val_folds=[4],indirect_test_fold_dependency=True,indirect_dependency_accepted=True)
        validate_refiner_reference(reference)
        with self.assertRaises(ValueError):validate_refiner_reference({**reference,'train_folds':[1,2,3,5]})
        with self.assertRaises(ValueError):validate_refiner_reference({**reference,'indirect_dependency_accepted':False})


if __name__=='__main__':unittest.main()
