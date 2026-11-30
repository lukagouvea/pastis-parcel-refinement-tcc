import importlib.util
import tempfile,json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from parcel_cascade.losses import OUTPUT_NAMES

class TinyThreeCascade(torch.nn.Module):
    def __init__(self):super().__init__();self.conv=torch.nn.Conv2d(6,3,3,padding=1)
    def forward(self,image,coarse):
        x=self.conv(torch.cat((image,coarse),1));return {k:x for k in OUTPUT_NAMES}


def fixture(root):
    from test_cascade_execution import fixture as binary_fixture
    binary_fixture(root)
    config=json.loads((root/'config.json').read_text());cache=Path(config['coarse_run']);base=cache/'coarse/official_out_of_fold';(base/'classes').mkdir()
    for pid in (1,2,3,4):
        p=np.load(base/f'probabilities/{pid}.npy');classes=p.argmax(0).astype('uint8');classes[5,5]=2;p[:,5,5]=[.1,.1,.8]
        np.save(base/f'classes/{pid}.npy',classes);np.save(base/f'probabilities/{pid}.npy',p)
        y=np.load(cache/f'inputs/targets/{pid}.npy');y[2,3]=2;np.save(cache/f'inputs/targets/{pid}.npy',y)
    config['training']['photometric']=dict(probability=1.,brightness=.1,contrast=.1)
    config['training']['epochs']=2
    (root/'config.json').write_text(json.dumps(config));(root/'source_provenance.json').write_text('{}')
    (root/'test_input_provenance.json').write_text(json.dumps(dict(files={})))


class ThreeClassTrainingTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('parcel_cascade.three_class_training'),'Missing full three-class training')
        from parcel_cascade import three_class_training
        return three_class_training
    def test_resume_matches_uninterrupted_three_class_weights_and_test_is_guarded(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'direct';b=Path(folder)/'resume';a.mkdir();b.mkdir();fixture(a);fixture(b)
            with self.assertRaises(ValueError):m.test(a,'rgb')
            original=m.train_epoch;calls=0
            def interrupted(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError('pause')
                return original(*args,**kwargs)
            with patch.object(m,'build_three_class_model',lambda checkpoint,mode,device:TinyThreeCascade().to(device)):
                m.train(a,'rgb')
                with patch.object(m,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'pause'):m.train(b,'rgb')
                m.train(b,'rgb')
                direct=torch.load(a/'full/rgb/last_checkpoint.pt',weights_only=False);resumed=torch.load(b/'full/rgb/last_checkpoint.pt',weights_only=False)
                for k,v in direct['model'].items():torch.testing.assert_close(v,resumed['model'][k],atol=0,rtol=0)
                self.assertEqual(direct['best_epoch'],resumed['best_epoch'])
                result=m.test(a,'rgb');self.assertEqual(result['metrics']['patches'],1)
            p=a/'full/rgb/test';classes=np.load(p/'classes/4.npy');mask=np.load(p/'masks/4.npy');prob=np.load(p/'probabilities/4.npy')
            self.assertEqual(prob.shape,(3,8,8));np.testing.assert_array_equal(mask,classes==1)
            self.assertEqual(result['metrics']['refined']['valid_pixels'],63)
            summary_path=a/'full/rgb/training_summary.json';saved_summary=summary_path.read_text()
            changed=json.loads(saved_summary);changed['best_epoch']=(changed['best_epoch']+1)%3
            summary_path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):m.test(a,'rgb')
            summary_path.write_text(saved_summary)
            (a/'full/rgb/best_model.pth').write_bytes(b'changed')
            with self.assertRaises(ValueError):m.test(a,'rgb')
