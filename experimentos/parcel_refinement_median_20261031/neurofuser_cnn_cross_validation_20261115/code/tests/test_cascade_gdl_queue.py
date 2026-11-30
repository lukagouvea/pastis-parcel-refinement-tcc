import importlib.util
import unittest
import hashlib,json

class AblationQueueTests(unittest.TestCase):
    def helper(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.cascade_gdl_ablation'),'Missing GDL ablation queue')
        from scripts.cascade_gdl_ablation import ablation_candidates,dependency_ready
        return ablation_candidates,dependency_ready
    def test_factorial_has_eight_candidates_and_resolves_loss_per_input(self):
        candidates,_=self.helper()
        winners=[dict(input='rgb',loss='bce_edge'),dict(input='10bands',loss='bce_dice')]
        rows=candidates(winners)
        self.assertEqual(len(rows),8);self.assertEqual(len({r['name'] for r in rows}),8)
        for mode,baseline in [('rgb','bce_edge'),('10bands','bce_dice')]:
            cells=[r for r in rows if r['input']==mode]
            self.assertEqual({(r['loss'],r['photometric']) for r in cells},{(baseline,False),(baseline,True),('gdl',False),('gdl',True)})
        with self.assertRaises(ValueError):candidates(winners[:1])
    def test_dependency_requires_all_jobs_completed_and_final_summary(self):
        _,ready=self.helper();queue=[dict(name='a',command=['python'])]
        state=dict(status='running',stages_sha256=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest(),jobs=[dict(name='a',status='running')])
        summary=dict(partial=False,test_evaluated=False,completed=16,expected=16)
        self.assertFalse(ready(state,queue,summary))
        state['status']='completed';state['jobs'][0]['status']='completed'
        self.assertTrue(ready(state,queue,summary))
        self.assertFalse(ready(state,queue,{**summary,'partial':True}))
        with self.assertRaises(RuntimeError):ready({**state,'status':'failed'},queue,summary)
        with self.assertRaises(ValueError):ready(state,queue,{**summary,'test_evaluated':True})
        with self.assertRaises(ValueError):ready({**state,'stages_sha256':'changed'},queue,summary)

class SourceManifestTests(unittest.TestCase):
    def test_config_change_with_unchanged_manifest_is_rejected(self):
        from scripts import cascade_gdl_ablation as a
        import tempfile,hashlib
        from pathlib import Path
        self.assertTrue(hasattr(a,'verify_manifest_files'),'Source config/split hashes not checked')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'config.json';path.write_text('original')
            proof=dict(files={'config.json':hashlib.sha256(path.read_bytes()).hexdigest()})
            a.verify_manifest_files(root,proof)
            path.write_text('changed')
            with self.assertRaises(ValueError):a.verify_manifest_files(root,proof)

class ConsolidationManifestTests(unittest.TestCase):
    def test_changed_candidate_plan_cannot_be_published(self):
        import tempfile,json,hashlib
        from pathlib import Path
        from scripts.run_cascade_gdl_augmentation import consolidate
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);weights=root/'initial.pth';weights.write_bytes(b'weights')
            candidates=root/'candidates.json';candidates.write_text('[{"name":"original"}]')
            config=root/'config.json';config.write_text(json.dumps(dict(initial_checkpoint=str(weights))))
            proof=dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (candidates,config)},external_files={},initial_checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
            (root/'resolved_provenance.json').write_text(json.dumps(proof));candidates.write_text('[{"name":"changed"}]')
            with self.assertRaises(ValueError):consolidate(root)

class ProducerCompletionTests(unittest.TestCase):
    def test_completed_jobs_do_not_allow_resolution_while_parent_is_finalizing(self):
        from scripts.cascade_gdl_ablation import dependency_ready
        queue=[dict(name='a',command=['python'])]
        state=dict(status='completed',stages_sha256=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest(),jobs=[dict(name='a',status='completed')])
        summary=dict(partial=False,test_evaluated=False,completed=16,expected=16)
        self.assertFalse(dependency_ready(state,queue,summary,producer_active=True))
        self.assertTrue(dependency_ready(state,queue,summary,producer_active=False))
    def test_process_check_handles_exit_and_pid_reuse(self):
        from scripts import cascade_gdl_ablation as a
        import tempfile
        from pathlib import Path
        self.assertTrue(hasattr(a,'producer_running'),'Missing source finalization guard')
        with tempfile.TemporaryDirectory() as folder:
            proc=Path(folder);source=proc/'campaign';path=proc/'101/cmdline';path.parent.mkdir()
            path.write_bytes(b'python\0run_cascade_loss_reselection.py\0run\0--root\0'+str(source).encode()+b'\0')
            self.assertTrue(a.producer_running(source,dict(pid=101),proc))
            path.write_bytes(b'python\0unrelated.py\0')
            self.assertFalse(a.producer_running(source,dict(pid=101),proc))
            path.unlink();self.assertFalse(a.producer_running(source,dict(pid=101),proc))

class SummaryReadOrderTests(unittest.TestCase):
    def test_final_bytes_are_read_after_producer_exit_check(self):
        from scripts import cascade_gdl_ablation as a
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        self.assertTrue(hasattr(a,'final_summary_bytes'),'Summary is captured before producer completion')
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder);path=source/'summary.json';path.write_bytes(b'intermediate')
            def finished(*args):
                path.write_bytes(b'final')
                return False
            with patch.object(a,'producer_running',finished):
                self.assertEqual(a.final_summary_bytes(source,{'pid':101}),b'final')
            with patch.object(a,'producer_running',lambda *args:True):
                self.assertIsNone(a.final_summary_bytes(source,{'pid':101}))
