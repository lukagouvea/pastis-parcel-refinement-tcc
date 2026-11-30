import importlib.util
import unittest


class CheckpointSelectionTests(unittest.TestCase):
    def helpers(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.checkpoint_selection'),'Missing AP/AR checkpoint selection')
        from scripts.checkpoint_selection import choose_epoch,verify_replay
        return choose_epoch,verify_replay

    def record(self,epoch,ap,ar,iou=.7,boundary=.75):
        return dict(epoch=epoch,validation=dict(patches=482,refined=dict(ap=ap,ar=ar,iou=iou,boundary_iou=boundary),loss_components=dict(loss=.2)))

    def test_ap_ar_selects_the_better_object_checkpoint(self):
        choose,_=self.helpers()
        rows=[self.record(0,.1,.2),self.record(1,.4,.5),self.record(2,.3,.4,iou=.8,boundary=.85)]
        self.assertEqual(choose(rows)['epoch'],1)

    def test_min_delta_and_ties_keep_previous_epoch(self):
        choose,_=self.helpers()
        rows=[self.record(0,.1,.2),self.record(1,.1001,.2),self.record(2,.1004,.2),self.record(3,.1004,.2)]
        self.assertEqual(choose(rows,min_delta=.0001)['epoch'],2)

    def test_invalid_order_nonfinite_and_cohort_changes_fail(self):
        choose,_=self.helpers()
        for rows in ([self.record(1,.2,.3),self.record(0,.1,.2)],
                     [self.record(0,.1,.2),self.record(0,.2,.3)],
                     [self.record(0,float('nan'),.2)]):
            with self.assertRaises(ValueError):choose(rows)
        rows=[self.record(0,.1,.2),self.record(1,.2,.3)]
        rows[1]['validation']['patches']=64
        with self.assertRaises(ValueError):choose(rows)

    def test_replay_checks_loss_and_metrics_before_accepting_confirmation(self):
        _,verify=self.helpers()
        original=[self.record(0,.1,.2),self.record(1,.2,.3)]
        verify(original,original,1)
        changed=[self.record(0,.1,.2),self.record(1,.21,.3)]
        with self.assertRaises(ValueError):verify(original,changed,1)
        changed=[self.record(0,.1,.2),self.record(1,.2,.3)]
        changed[1]['validation']['loss_components']['loss']=.3
        with self.assertRaises(ValueError):verify(original,changed,1)
        with self.assertRaises(ValueError):verify(original,original[:1],1)


if __name__=='__main__':unittest.main()

class ConfirmationTests(unittest.TestCase):
    def test_other_epoch_confirmation_cannot_be_attributed_to_selected_checkpoint(self):
        from scripts import checkpoint_selection as selection
        self.assertTrue(hasattr(selection,'confirmed_validation'),'Missing epoch/cohort confirmation guard')
        selected=dict(epoch=1,val_subset=dict(patches=64,refined=dict(ap=.3,ar=.4)))
        wrong=dict(best_epoch=2,validation=dict(patches=482,refined=dict(ap=.5,ar=.6)))
        with self.assertRaises(ValueError):selection.confirmed_validation(selected,wrong)
        correct={**wrong,'best_epoch':1}
        self.assertEqual(selection.confirmed_validation(selected,correct),correct['validation'])
        selected=dict(epoch=9,validation=dict(patches=482,refined=dict(ap=.3,ar=.4)))
        self.assertEqual(selection.confirmed_validation(selected,wrong),selected['validation'])

class AuditBindingTests(unittest.TestCase):
    def test_confirmation_metrics_change_after_audit_is_rejected(self):
        from scripts import checkpoint_selection as selection
        import tempfile
        from pathlib import Path
        self.assertTrue(hasattr(selection,'confirmation_hashes'),'Missing binding of full confirmation metrics')
        self.assertTrue(hasattr(selection,'verify_confirmation_hashes'),'Missing verification of confirmation hashes')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'validation_full').mkdir()
            (root/'summary.json').write_text('{"validation": {"iou": 0.7}}')
            (root/'validation_full/metrics.json').write_text('{"iou": 0.7}')
            proof=selection.confirmation_hashes(root)
            selection.verify_confirmation_hashes(root,proof)
            (root/'summary.json').write_text('{"validation": {"iou": 0.8}}')
            with self.assertRaises(ValueError):selection.verify_confirmation_hashes(root,proof)
            (root/'summary.json').write_text('{"validation": {"iou": 0.7}}')
            (root/'validation_full/metrics.json').write_text('{"iou": 0.9}')
            with self.assertRaises(ValueError):selection.verify_confirmation_hashes(root,proof)
