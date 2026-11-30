import hashlib
import json
from pathlib import Path
import tempfile
import unittest

try:
    from scripts import pilot_dependencies
    from scripts.pilot_dependencies import completed_pilot
except ImportError:
    completed_pilot = None


class DependencyTests(unittest.TestCase):
    def test_direct_trial_cannot_bypass_waiting_or_failed_preflight(self):
        self.assertTrue(hasattr(pilot_dependencies,'require_trial_prerequisites'), 'Direct trial prerequisite guard is missing')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            settings={'after_pilot':str(p/'previous'),'prerequisite_provenance':{'after_pilot':'expected'}}
            (p/'pilot_config.json').write_text(json.dumps(settings))
            with self.assertRaises(RuntimeError):pilot_dependencies.require_trial_prerequisites(p)
            for state in ['waiting','gpu_preflight','failed']:
                (p/'dependency_status.json').write_text(json.dumps({'status':state}))
                with self.assertRaises(RuntimeError):pilot_dependencies.require_trial_prerequisites(p)
            (p/'pilot_config.json').write_text('{}')
            pilot_dependencies.require_trial_prerequisites(p)

    def test_incomplete_failed_and_changed_prerequisite_cannot_release_queue(self):
        self.assertIsNotNone(completed_pilot, 'Queue dependencies are not implemented')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            (p/'source_provenance.json').write_text('{}')
            proof=hashlib.sha256(b'{}').hexdigest()
            queue=[{'name':'bce','command':['python','train.py']}]
            (p/'queue.json').write_text(json.dumps(queue))
            signature=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
            def state(status,job='running'):
                (p/'pipeline_status.json').write_text(json.dumps({'status':status,'stages_sha256':signature,'jobs':[{'name':'bce','status':job}]}))
            self.assertFalse(completed_pilot(p,proof))
            state('running'); self.assertFalse(completed_pilot(p,proof))
            state('failed')
            with self.assertRaises(RuntimeError): completed_pilot(p,proof)
            state('completed','completed')
            self.assertFalse(completed_pilot(p,proof))  # status precedes final consolidation
            summary={'partial':False,'test_evaluated':False,'results':[{'candidate_name':'bce','test_evaluated':False}]}
            (p/'summary.json').write_text(json.dumps(summary))
            self.assertTrue(completed_pilot(p,proof))
            (p/'source_provenance.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError): completed_pilot(p,proof)

    def test_completed_label_does_not_override_incomplete_jobs_or_test_access(self):
        self.assertIsNotNone(completed_pilot, 'Queue dependencies are not implemented')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder); (p/'source_provenance.json').write_text('{}')
            proof=hashlib.sha256(b'{}').hexdigest();queue=[{'name':'dice','command':[]}]
            (p/'queue.json').write_text(json.dumps(queue))
            signature=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
            status={'status':'completed','stages_sha256':signature,'jobs':[{'name':'dice','status':'queued'}]}
            (p/'pipeline_status.json').write_text(json.dumps(status))
            with self.assertRaises(ValueError):completed_pilot(p,proof)
            status['jobs'][0]['status']='completed';(p/'pipeline_status.json').write_text(json.dumps(status))
            (p/'summary.json').write_text(json.dumps({'partial':False,'test_evaluated':True,'results':[{}]}))
            with self.assertRaises(ValueError):completed_pilot(p,proof)


if __name__=='__main__':unittest.main()
