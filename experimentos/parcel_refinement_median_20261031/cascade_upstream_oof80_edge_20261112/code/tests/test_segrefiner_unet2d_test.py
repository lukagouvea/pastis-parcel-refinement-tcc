import json
from pathlib import Path
import tempfile
import unittest
from scripts.evaluate_segrefiner_unet2d import validate_unet_producer,validate_unet_campaign
from scripts import evaluate_segrefiner_hrnet as base


class UNetTestGuards(unittest.TestCase):
    def test_producer_is_unet1_excluding_train_and_validation_and_pins_epoch(self):
        row=dict(patch_id=5,fold=5)
        expected=dict(checkpoint_sha256='weights',best_epoch=21,source_provenance_sha256='sources',normalization={'source':'train only'})
        meta=dict(model='unet2d',patch_id=5,geographic_fold=5,producer_fold=1,folds=dict(train=[1,2,3],val=[4],test=[5]),
                  epoch=21,checkpoint_sha256='weights',source_provenance_sha256='sources',normalization={'source':'train only'},temporal_mode='median')
        validate_unet_producer(row,meta,expected)
        for change in (dict(model='hrnet'),dict(epoch=60),dict(checkpoint_sha256='other'),dict(geographic_fold=4),
                       dict(source_provenance_sha256='other'),dict(normalization={'source':'all folds'})):
            with self.assertRaises(ValueError):validate_unet_producer(row,{**meta,**change},expected)

    def test_complete_unet_oof_required_before_refinement(self):
        state=dict(status='completed');audit=dict(valid=True,model='unet2d',patches=2433,producers=[1,2,3,4,5],source_provenance_sha256='sha')
        c=dict(model='unet2d',num_classes=3,temporal_mode='median')
        validate_unet_campaign(state,audit,c,'sha')
        for bad in ({**audit,'valid':False},{**audit,'patches':496},{**audit,'model':'hrnet'},{**audit,'source_provenance_sha256':'other'}):
            with self.assertRaises(ValueError):validate_unet_campaign(state,bad,c,'sha')
        with self.assertRaises(ValueError):validate_unet_campaign(dict(status='running'),audit,c,'sha')

    def test_common_verification_cannot_mislabel_a_producer(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'config.json').write_text(json.dumps(dict(evaluation_fold=5,training_performed=False,coarse_source='HRNet')))
            (root/'source_provenance.json').write_text(json.dumps(dict(files={})))
            (root/'rows.json').write_text(json.dumps([dict(patch_id=5,fold=5)]))
            with self.assertRaises(ValueError):base.verify(root,producer='U-Net2D')


if __name__=='__main__':unittest.main()
