import importlib.util
import unittest

class LossReselectionTests(unittest.TestCase):
    def helpers(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.cascade_loss_reselection'),'Missing loss AP/AR screen')
        from scripts.cascade_loss_reselection import recovery_plan,rank_losses,validate_result
        return recovery_plan,rank_losses,validate_result
    def row(self,epoch,ap,ar,best):
        return dict(epoch=epoch,best_epoch=best,validation=dict(patches=64,refined=dict(ap=ap,ar=ar)))
    def test_plan_replays_selected_epoch_and_distinguishes_current_from_best_model(self):
        plan,_,_=self.helpers()
        h=[self.row(0,.1,.2,0),self.row(1,.2,.3,1),self.row(2,.3,.4,1),self.row(3,.2,.3,3)]
        p=plan(h,dict(best_epoch=3,validation=dict(patches=482)))
        self.assertTrue(p['replay_required']);self.assertEqual(p['epoch'],2);self.assertTrue(p['use_current_model'])
        p=plan(h,dict(best_epoch=2,validation=dict(patches=482)))
        self.assertFalse(p['replay_required'])
    def result(self,name,mode,ap,ar):
        return dict(name=name,input=mode,epoch=1,validation=dict(patches=482,refined=dict(ap=ap,ar=ar)),test_evaluated=False)
    def test_rank_uses_complete_confirmation_balanced_ap_ar_and_one_winner_per_input(self):
        _,rank,_=self.helpers()
        rows=[self.result('rgb_a','rgb',.4,.2),self.result('rgb_b','rgb',.35,.4),self.result('ten_a','10bands',.3,.5)]
        winners=rank(rows,{r['name'] for r in rows})
        self.assertEqual({r['input']:r['name'] for r in winners},{'rgb':'rgb_b','10bands':'ten_a'})
        with self.assertRaises(ValueError):rank(rows,{'missing'})
        with self.assertRaises(ValueError):rank(rows+[rows[0]],{r['name'] for r in rows})
    def test_wrong_epoch_cohort_or_test_cannot_be_published(self):
        _,_,validate=self.helpers()
        result=self.result('rgb_a','rgb',.3,.4)
        validate(result,dict(name='rgb_a',input='rgb',epoch=1))
        for changed in ({**result,'epoch':2},{**result,'test_evaluated':True},
                        {**result,'validation':dict(patches=64,refined=dict(ap=.3,ar=.4))}):
            with self.assertRaises(ValueError):validate(changed,dict(name='rgb_a',input='rgb',epoch=1))

class CurrentStateTests(unittest.TestCase):
    def test_extracts_current_epoch_weights_instead_of_geometric_best(self):
        from scripts import cascade_loss_reselection as r
        self.assertTrue(hasattr(r,'selected_state'),'Missing current-epoch checkpoint extraction')
        checkpoint=dict(epoch=2,model={'weight':99},best_state={'weight':42},best_epoch=1)
        self.assertEqual(r.selected_state(checkpoint,2),{'weight':99})
        with self.assertRaises(ValueError):r.selected_state(checkpoint,1)

class StagingIsolationTests(unittest.TestCase):
    def test_different_campaign_roots_cannot_share_native_candidate_output(self):
        from scripts import cascade_loss_reselection as r
        self.assertTrue(hasattr(r,'native_staging_root'),'Missing per-campaign staging namespace')
        self.assertNotEqual(r.native_staging_root('/tmp/campaign_a','rgb_bce'),r.native_staging_root('/tmp/campaign_b','rgb_bce'))
        self.assertEqual(r.native_staging_root('/tmp/campaign_a','rgb_bce'),r.native_staging_root('/tmp/campaign_a','rgb_bce'))

class PublishedResultTests(unittest.TestCase):
    def test_resume_cannot_reseal_result_modified_after_audit(self):
        from scripts import cascade_loss_reselection as r
        import tempfile,json,hashlib
        from pathlib import Path
        self.assertTrue(hasattr(r,'verified_published_result'),'Missing immutable published-result guard')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'result.json'
            data=dict(name='rgb_bce',files_sha256={'metrics':'original'})
            path.write_text(json.dumps(data))
            audit=dict(valid=True,result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files_sha256=data['files_sha256'])
            self.assertEqual(r.verified_published_result(path,audit),data)
            path.write_text(json.dumps({**data,'name':'changed'}))
            with self.assertRaises(ValueError):r.verified_published_result(path,audit)
            path.unlink()
            with self.assertRaises((ValueError,FileNotFoundError)):r.verified_published_result(path,audit)

class FreshSelectionTests(unittest.TestCase):
    def test_fresh_screen_selects_actual_epoch_after_complete_three_epoch_history(self):
        from scripts import cascade_loss_reselection as r
        self.assertTrue(hasattr(r,'effective_plan'),'Missing fresh-screen selected-epoch guard')
        self.assertTrue(hasattr(r,'ap_ar_score'),'Missing online AP/AR criterion')
        p=dict(name='rgb_bce',input='rgb',fresh_training=True,max_epochs=3)
        h=[dict(epoch=i,validation=dict(patches=64,refined=dict(ap=ap,ar=ar))) for i,ap,ar in [(0,.1,.1),(1,.4,.5),(2,.3,.4),(3,.2,.4)]]
        self.assertEqual(r.effective_plan(p,h)['epoch'],1)
        self.assertAlmostEqual(r.ap_ar_score(h[1]['validation']),.45)
        with self.assertRaises(ValueError):r.effective_plan(p,h[:2])

class FreshPreparationTests(unittest.TestCase):
    def test_prepared_campaign_cannot_silently_change_between_replay_and_fresh(self):
        import tempfile,json
        from pathlib import Path
        from scripts.run_cascade_loss_reselection import prepare
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'source_provenance.json').write_text('{}')
            (root/'plan.json').write_text(json.dumps(dict(fresh_training=False)))
            with self.assertRaises(ValueError):prepare(root,fresh=True)
