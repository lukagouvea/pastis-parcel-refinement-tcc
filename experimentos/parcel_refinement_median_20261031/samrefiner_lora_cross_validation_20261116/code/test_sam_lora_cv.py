import importlib.util,json,tempfile,unittest
from pathlib import Path

WORKER=Path(__file__).with_name('run_samrefiner_lora_split.py')
def worker():
    assert WORKER.exists(),'Split-aware LoRA worker is missing'
    spec=importlib.util.spec_from_file_location('sam_lora_split',WORKER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Tests(unittest.TestCase):
    def test_all_split_routing_excludes_own_test_and_uses_actual_rows(self):
        m=worker()
        for split,(train,val,test) in enumerate([([1,2,3],4,5),([2,3,4],5,1),([3,4,5],1,2),([4,5,1],2,3),([5,1,2],3,4)],1):
            m.SPLIT=split;parts=m.partition()
            self.assertEqual(parts,dict(train=train,val=[val],test=[test]))
            for key,allowed in parts.items():
                d=m.dataset(Path('/tmp'),key,'hrnet')
                self.assertEqual({r['fold'] for r in d.rows},set(allowed))
                self.assertEqual(len({r['patch_id'] for r in d.rows}),len(d))
            self.assertNotIn(test,train+[val])

    def test_cache_reuse_rejects_validation_and_wrong_fold(self):
        m=worker()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'cache/train/7.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(part='val',fold=2,patch_id=7,sha256='bad')))
            with self.assertRaises(ValueError):m.reusable_train_record(root,dict(patch_id=7,fold=2))
            path.write_text(json.dumps(dict(part='train',fold=3,patch_id=7,sha256='bad')))
            with self.assertRaises(ValueError):m.reusable_train_record(root,dict(patch_id=7,fold=2))

if __name__=='__main__':unittest.main()
