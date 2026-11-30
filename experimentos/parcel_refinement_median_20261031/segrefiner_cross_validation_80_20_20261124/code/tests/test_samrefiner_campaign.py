from pathlib import Path
import tempfile
import unittest
import json
import shutil
import os
from unittest.mock import patch
import numpy as np


class SamCampaignTests(unittest.TestCase):
    def test_geometry_matches_existing_metrics(self):
        from parcel_samrefiner.campaign import Geometry
        from parcel_segrefiner.metrics import PairedMetrics
        target=np.zeros((16,16),np.uint8);target[3:11,3:11]=1;target[:2]=19
        coarse=np.roll(target==1,1,axis=1);refined=target==1
        a=Geometry();a.update(refined,target)
        b=PairedMetrics(2);b.update(coarse,refined,target,coarse.astype(float),refined.astype(float))
        for k in ['iou','boundary_iou']:self.assertAlmostEqual(a.compute()[k],b.compute()['refined'][k])

    def test_split_specific_selection_uses_both_producers_and_rejects_missing(self):
        from parcel_samrefiner.campaign import pick
        rows=[]
        for name,hr,un in [('a',.9,.1),('b',.7,.7)]:
            rows.append(dict(name=name,backbone='vit_b',iterations=1,strength=30,gamma=4,
                metrics={p:dict(iou=v,boundary_iou=v) for p,v in [('hrnet',hr),('unet2d',un)]}))
        self.assertEqual(pick(rows)['name'],'b')
        del rows[0]['metrics']['unet2d']
        with self.assertRaises(ValueError):pick(rows)

    def test_probability_matches_native_logit_threshold_including_zero(self):
        from parcel_samrefiner.backend import probability_from_logits
        z=np.array([[-100.,-.001,0.,.001,100.]],np.float32)
        p=probability_from_logits(z)
        np.testing.assert_array_equal(p>=.5,z>0)
        self.assertTrue(np.isfinite(p).all());self.assertTrue(((p>=0)&(p<=1)).all())

    def test_predeclared_grid_and_queue_select_before_test(self):
        from parcel_samrefiner.campaign import grid,queue
        configs=grid()
        self.assertEqual(len(configs),18)
        self.assertIn(dict(strength=30.,gamma=4.,iterations=5),configs)
        q=queue(Path('/tmp/sam'));names=[r['name'] for r in q]
        self.assertLess(names.index('select'),names.index('test_1'))
        self.assertEqual(names[-1],'visuals')

    def test_small_campaign_search_selection_resume_metrics_and_visuals(self):
        from parcel_samrefiner import campaign as c
        from parcel_samrefiner.visuals import generate
        from parcel_hrnet.engine import digest,save_json
        from parcel_cascade.folds import fold_spec
        class FakeBackend:
            def __init__(self,*args):pass
            def encode(self,image):return image
            def refine(self,encoding,coarse,strength,gamma,iterations):
                out={}
                for i in iterations:
                    mask=np.roll(coarse,int(i==1),axis=1)
                    out[i]=dict(mask=mask,probability=np.where(mask,.9,.1).astype(np.float32),candidate=0,predicted_iou=[.8,.5,.4])
                return out
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);cache=root/'cache';rows=[];proof={}
            for fold in range(1,6):
                pid=fold;row=dict(patch_id=pid,fold=fold,dates=[20180101]);rows.append(row)
                target=np.zeros((32,32),np.uint8);target[5:26,7:25]=1;target[:2]=19
                image=np.random.default_rng(pid).normal(size=(10,32,32)).astype(np.float32)
                mask=np.roll(target==1,1,axis=1).astype(np.uint8)
                arrays={f'inputs/images/{pid}.npy':image,f'inputs/targets/{pid}.npy':target,
                    f'coarse/official_out_of_fold/masks/{pid}.npy':mask,
                    f'coarse/official_out_of_fold/probabilities/{pid}.npy':np.stack([1-mask,mask,np.zeros_like(mask)]).astype(np.float32)}
                for relative,value in arrays.items():
                    path=cache/relative;path.parent.mkdir(parents=True,exist_ok=True);np.save(path,value);proof[relative]=digest(path)
            config=dict(producers={p:str(cache) for p in c.PRODUCERS},checkpoints={b:dict(sha256='fake') for b in c.BACKBONES})
            splits={str(i):{k:[row for row in rows if row['fold'] in folds] for k,folds in fold_spec(i).items()} for i in range(1,6)}
            save_json(root/'config.json',config);save_json(root/'rows.json',rows);save_json(root/'splits.json',splits)
            save_json(root/'sampling.json',{str(i):dict(patch_ids=[splits[str(i)]['val'][0]['patch_id']]) for i in range(1,6)})
            save_json(root/'cache_provenance.json',{p:proof for p in c.PRODUCERS})
            save_json(root/'comparison_patches.json',[dict(id=row['patch_id']) for row in rows])
            files={p.name:digest(p) for p in root.glob('*.json')}
            save_json(root/'source_provenance.json',dict(files=files))
            for b in c.BACKBONES:save_json(root/f'preflight/{b}.json',dict(valid=True))
            with patch.object(c,'Backend',FakeBackend):
                for b in c.BACKBONES:c.search(root,b)
                c.select(root)
                for i in range(1,6):
                    self.assertEqual(c.selected(root,i)['backbone'],'vit_b')
                    self.assertNotEqual(splits[str(i)]['val'][0]['fold'],splits[str(i)]['test'][0]['fold'])
                    c.evaluate(root,i)
                # A completed export is resumed, not recomputed.
                with patch.object(FakeBackend,'refine',side_effect=AssertionError('Recomputed completed patch')):c.evaluate(root,1)
            c.summarize(root)
            for file in ['panel_style.py','table_style.py']:
                path=root/'code/artifact_templates'/file;path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(Path('/workspace/pastis-parcel-refinement/reports/bce_edge_panel_fold5_20261111')/file.replace('panel_style','generate_panel').replace('table_style','generate_metrics'),path)
            generate(root)
            self.assertTrue((root/'visuals/paineis_e_metricas.pdf').is_file())
            self.assertTrue((root/'visuals/extremos/melhor_pior_aleatorio.pdf').is_file())
            c.verify_seal(root/'visuals',root)
            if os.environ.get('SAM_REPORT_SMOKE_DIR'):
                shutil.copytree(root/'visuals',os.environ['SAM_REPORT_SMOKE_DIR'],dirs_exist_ok=True)
            # Incomplete or changed resumable exports must fail closed.
            path=root/'test/split_1/hrnet/evaluation/masks/5.npy';path.write_bytes(b'changed')
            with patch.object(c,'Backend',FakeBackend),self.assertRaises(ValueError):c.evaluate(root,1)


if __name__=='__main__':unittest.main()
