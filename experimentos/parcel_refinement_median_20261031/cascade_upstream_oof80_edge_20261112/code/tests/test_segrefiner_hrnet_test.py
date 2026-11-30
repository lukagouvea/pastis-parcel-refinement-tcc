import unittest
import tempfile
from pathlib import Path
import hashlib
import numpy as np
from scripts.evaluate_segrefiner_hrnet import validate_test_rows,validate_producer,validate_arrays


class HRNetTestGuards(unittest.TestCase):
    def test_only_unique_disjoint_test_fold_ids_are_allowed(self):
        validate_test_rows([dict(patch_id=5,fold=5)],{1,2,3,4})
        for rows in ([],[dict(patch_id=5,fold=4)],[dict(patch_id=1,fold=5)],
                     [dict(patch_id=5,fold=5),dict(patch_id=5,fold=5)]):
            with self.assertRaises(ValueError):validate_test_rows(rows,{1,2,3,4})

    def test_producer_must_be_the_pinned_hrnet_checkpoint_with_fixed_split(self):
        row=dict(patch_id=5,fold=5)
        meta=dict(patch_id=5,geographic_fold=5,producer_fold=1,
                  folds=dict(train=[1,2,3],val=[4],test=[5]),checkpoint_sha256='expected')
        validate_producer(row,meta,'expected')
        for change in (dict(geographic_fold=4),dict(producer_fold=2),dict(checkpoint_sha256='other'),
                       dict(folds=dict(train=[1,2,3,5],val=[4],test=[5]))):
            with self.assertRaises(ValueError):validate_producer(row,{**meta,**change},'expected')

    def test_initial_weights_and_cache_manifest_must_match_training_provenance(self):
        from scripts.evaluate_segrefiner_hrnet import verify_reference_files
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'inputs').mkdir();initial=root/'initial.pth';manifest=root/'inputs/manifest.json'
            initial.write_bytes(b'initial');manifest.write_text('{"temporal_mode":"median"}')
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            c=dict(initial_checkpoint=str(initial),coarse_run=str(root))
            proof=dict(initial_checkpoint_sha256=sha(initial),cached_image_manifest_sha256=sha(manifest))
            verify_reference_files(c,proof)
            manifest.write_text('{"temporal_mode":"first"}')
            with self.assertRaises(ValueError):verify_reference_files(c,proof)
            manifest.write_text('{"temporal_mode":"median"}');initial.write_bytes(b'other weights')
            with self.assertRaises(ValueError):verify_reference_files(c,proof)

    def test_original_hard_masks_and_probabilities_are_validated_not_repaired(self):
        target=np.zeros((8,8),np.uint8);image=np.zeros((10,8,8),np.float32)
        classes=np.zeros((8,8),np.uint8);classes[2:5,2:5]=1
        mask=(classes==1).astype(np.uint8);p=np.stack((1-mask,mask,np.zeros_like(mask))).astype(np.float32)
        validate_arrays(image,target,mask,classes,p)
        for args in ((image[:3],target,mask,classes,p),(image,target,1-mask,classes,p),
                     (image,target,mask,classes,p*.5),(image,target,mask,classes,p[:2]),
                     (image,target,mask,classes,np.full_like(p,np.nan))):
            with self.assertRaises(ValueError):validate_arrays(*args)


if __name__=='__main__':unittest.main()
