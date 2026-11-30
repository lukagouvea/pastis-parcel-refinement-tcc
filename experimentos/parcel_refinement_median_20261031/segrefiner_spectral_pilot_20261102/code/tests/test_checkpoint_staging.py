import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from scripts.checkpoint_staging import Stager,job_complete
except ImportError:
    Stager=job_complete=None


class StagingTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(Stager,'Checkpoint staging not implemented')

    def test_existing_directory_is_never_redirected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir();native=p/'native'
            stager=Stager(campaign,native,min_free=0)
            existing=campaign/'trials/rgb_bce';existing.mkdir(parents=True);(existing/'sentinel').write_text('keep')
            self.assertFalse(stager.stage('trials','rgb_bce','trial_rgb_bce'))
            self.assertFalse(existing.is_symlink());self.assertEqual((existing/'sentinel').read_text(),'keep')

    def test_capacity_reserves_atomic_checkpoint_peaks_for_other_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir()
            stager=Stager(campaign,p/'native',min_free=0)
            stager.peak_bytes=300;stager.reserve_bytes=200
            from collections import namedtuple
            usage=namedtuple('Usage','total used free')(1000,400,600)
            with patch('scripts.checkpoint_staging.shutil.disk_usage',return_value=usage):
                self.assertTrue(stager.stage('trials','first','trial_first'))
                self.assertFalse(stager.stage('trials','second','trial_second'))

    def test_atomic_archive_preserves_every_byte_and_records_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir();native=p/'native'
            stager=Stager(campaign,native,min_free=0)
            self.assertTrue(stager.stage('trials','rgb_bce','trial_rgb_bce'))
            link=campaign/'trials/rgb_bce';target=link.resolve()
            (link/'last_checkpoint.pt').write_bytes(b'checkpoint')
            (link/'subfolder').mkdir();(link/'subfolder/metrics.json').write_text('{"iou":0.7}')
            entry=stager.state['entries'][0];stager.archive(entry)
            self.assertTrue(link.is_symlink());self.assertNotEqual(link.resolve(),target)
            self.assertEqual((link/'last_checkpoint.pt').read_bytes(),b'checkpoint')
            self.assertEqual((link/'subfolder/metrics.json').read_text(),'{"iou":0.7}')
            self.assertFalse(target.exists());self.assertEqual(entry['phase'],'archived')
            self.assertEqual(set(entry['files_sha256']),{'last_checkpoint.pt','subfolder/metrics.json'})

    def test_failed_copy_verification_keeps_original_canonical_data(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir();native=p/'native'
            stager=Stager(campaign,native,min_free=0);stager.stage('trials','rgb_bce','trial_rgb_bce')
            link=campaign/'trials/rgb_bce';target=link.resolve();(target/'checkpoint').write_bytes(b'original')
            import shutil
            original=shutil.copytree
            def corrupt(source,destination):
                result=original(source,destination);(Path(destination)/'checkpoint').write_bytes(b'changed');return result
            with patch('scripts.checkpoint_staging.shutil.copytree',corrupt):
                with self.assertRaises(ValueError):stager.archive(stager.state['entries'][0])
            self.assertEqual(link.resolve(),target);self.assertEqual((link/'checkpoint').read_bytes(),b'original')

    def test_full_output_is_eligible_only_after_test_completes(self):
        state={'jobs':[{'name':'full_rgb','status':'completed'},{'name':'test_rgb','status':'running'}]}
        self.assertFalse(job_complete(state,'test_rgb'))
        state['jobs'][1]['status']='completed';self.assertTrue(job_complete(state,'test_rgb'))

    def test_source_change_during_copy_is_not_published(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir();native=p/'native'
            stager=Stager(campaign,native,min_free=0);stager.stage('trials','rgb_bce','trial_rgb_bce')
            link=campaign/'trials/rgb_bce';target=link.resolve();(target/'checkpoint').write_bytes(b'original')
            import shutil
            original=shutil.copytree
            def concurrent_write(source,destination):
                result=original(source,destination);(Path(source)/'checkpoint').write_bytes(b'newer');return result
            with patch('scripts.checkpoint_staging.shutil.copytree',concurrent_write):
                with self.assertRaises(ValueError):stager.archive(stager.state['entries'][0])
            self.assertEqual(link.resolve(),target)
            self.assertEqual((link/'checkpoint').read_bytes(),b'newer')

    def test_restart_after_partial_cleanup_keeps_full_archive_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);campaign=p/'experiment';campaign.mkdir();native=p/'native'
            stager=Stager(campaign,native,min_free=0);stager.stage('trials','rgb_bce','trial_rgb_bce')
            link=campaign/'trials/rgb_bce';source=link.resolve()
            (source/'first').write_bytes(b'one');(source/'second').write_bytes(b'two')
            import shutil
            def interrupted_cleanup(path):
                (Path(path)/'first').unlink();raise OSError('simulated interrupted cleanup')
            with patch('scripts.checkpoint_staging.shutil.rmtree',interrupted_cleanup):
                with self.assertRaises(OSError):stager.archive(stager.state['entries'][0])
            self.assertNotEqual(link.resolve(),source)
            entry=stager.state['entries'][0]
            stager.archive(entry)
            self.assertEqual(set(entry['files_sha256']),{'first','second'})
            self.assertEqual((link/'first').read_bytes(),b'one')
            self.assertEqual((link/'second').read_bytes(),b'two')
            self.assertFalse(source.exists())


if __name__=='__main__':unittest.main()
