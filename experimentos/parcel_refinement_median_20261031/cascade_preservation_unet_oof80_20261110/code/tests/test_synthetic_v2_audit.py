import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class SyntheticV2AuditTests(unittest.TestCase):
    def test_cli_reads_only_training_targets_and_reports_out_of_band_cases(self):
        script=Path(__file__).resolve().parents[1]/'scripts/audit_synthetic_v2.py'
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);targets=root/'targets';targets.mkdir()
            target=np.zeros((32,32),np.uint8);target[5:25,5:25]=1;target[:2]=19
            np.save(targets/'7.npy',target)
            manifest=root/'split.json';manifest.write_text(json.dumps(dict(train=[dict(patch_id=7,fold=1)],test=[dict(patch_id=9,fold=5)])))
            out=root/'audit'
            result=subprocess.run([sys.executable,str(script),'--manifest',str(manifest),'--targets',str(targets),'--output',str(out),'--epochs','1','--no-plot'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['samples'],4);self.assertFalse(summary['producer_predictions_accessed']);self.assertFalse(summary['test_arrays_accessed'])
            self.assertEqual(set(summary['target_sha256']),{'7.npy'})
            self.assertEqual(summary['in_band_count']+summary['fallback_count'],4)
            self.assertEqual(len((out/'samples.csv').read_text().splitlines()),5)
            manifest.write_text(json.dumps(dict(train=[dict(patch_id=7,fold=5)])))
            rejected=subprocess.run([sys.executable,str(script),'--manifest',str(manifest),'--targets',str(targets),'--output',str(root/'bad'),'--no-plot'],capture_output=True,text=True)
            self.assertNotEqual(rejected.returncode,0);self.assertIn('folds1',rejected.stderr)


if __name__=='__main__':unittest.main()
