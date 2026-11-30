import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.run_temporal_median_experiment import run_stages


class PipelineTests(unittest.TestCase):
    def test_dependency_failure_blocks_refiner_and_resume_skips_completed_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);order=root/'order.txt';ready=root/'ready'
            def command(label,requires_ready=False):
                code='from pathlib import Path;import sys;'
                if requires_ready:code+='sys.exit(9) if not Path('+repr(str(ready))+').exists() else None;'
                code+='p=Path('+repr(str(order))+');p.write_text((p.read_text() if p.exists() else "")+'+repr(label+'\n')+')'
                return [sys.executable,'-c',code]
            stages=[{'name':'hrnet_prepare','command':command('prepare')},
                    {'name':'hrnet_oof','command':command('oof',True)},
                    {'name':'segrefiner','command':command('segrefiner')}]
            with self.assertRaises(RuntimeError):run_stages(root,stages)
            self.assertEqual(order.read_text(),'prepare\n')
            self.assertEqual(json.loads((root/'pipeline_status.json').read_text())['status'],'failed')
            ready.touch()
            run_stages(root,stages)
            self.assertEqual(order.read_text(),'prepare\noof\nsegrefiner\n')
            self.assertEqual(json.loads((root/'pipeline_status.json').read_text())['status'],'completed')


if __name__=='__main__':unittest.main()
