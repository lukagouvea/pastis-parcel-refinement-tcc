import importlib.util
import unittest,tempfile,json,hashlib
from pathlib import Path

class ThreeClassProvenanceTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.cascade_three_class_protocol'),'Missing three-class OOF provenance')
        from scripts import cascade_three_class_protocol
        return cascade_three_class_protocol
    def fixture(self,root):
        paths=['inputs/images/7.npy','inputs/targets/7.npy','coarse/official_out_of_fold/masks/7.npy','coarse/official_out_of_fold/probabilities/7.npy','coarse/official_out_of_fold/classes/7.npy']
        hashes={}
        for name in paths:
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode());hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        meta=root/'coarse/official_out_of_fold/metadata/7.json';meta.parent.mkdir(parents=True)
        value=dict(folds=dict(train=[1,2,3],val=[4],test=[5]),artifacts_sha256={k:hashes[f'coarse/official_out_of_fold/{k}/7.npy'] for k in ('classes','masks','probabilities')})
        meta.write_text(json.dumps(value));hashes[str(meta.relative_to(root))]=hashlib.sha256(meta.read_bytes()).hexdigest()
        del hashes['coarse/official_out_of_fold/classes/7.npy']
        return hashes
    def test_test_class_hash_comes_from_authenticated_metadata_without_array_reads(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);known=self.fixture(root);classes=root/'coarse/official_out_of_fold/classes/7.npy';expected=hashlib.sha256(classes.read_bytes()).hexdigest();classes.unlink()
            proof=m.patch_provenance(root,dict(patch_id=7,fold=5),known,verify_arrays=False)
            self.assertEqual(proof['coarse/official_out_of_fold/classes/7.npy'],expected)
            with self.assertRaises(FileNotFoundError):m.patch_provenance(root,dict(patch_id=7,fold=5),known,verify_arrays=True)
    def test_corrupted_class_or_nonheldout_coarse_is_rejected(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);known=self.fixture(root)
            m.patch_provenance(root,dict(patch_id=7,fold=5),known,verify_arrays=True)
            (root/'coarse/official_out_of_fold/classes/7.npy').write_bytes(b'changed')
            with self.assertRaises(ValueError):m.patch_provenance(root,dict(patch_id=7,fold=5),known,verify_arrays=True)
            with self.assertRaises(ValueError):m.patch_provenance(root,dict(patch_id=7,fold=1),known,verify_arrays=False)

if __name__=='__main__':unittest.main()
