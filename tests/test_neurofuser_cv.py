"""Catch rotated split leakage, incorrect averaging and incomplete global OOF."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests import test_parcel_unet2d
from parcel_hrnet.engine import save_json,digest,save_array
from parcel_unet2d.engine import train_fold,evaluate_fold
from parcel_neurofixer.campaign import audit_export,validate_refiner_reference
from parcel_hrnet.data import FOLDS


class NeuroFuserCVTests(unittest.TestCase):
    def fixture(self,root,split):
        c=test_parcel_unet2d.ParcelUNetTests().fixture(root,1)
        c.update(model='neurofuser_basic_cnn',latent_dim=16,split_id=split,folds=[split])
        save_json(root/'config.json',c);return c

    def test_rotated_real_training_exports_fold1_and_rejects_wrong_refiner(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=self.fixture(root,2)
            train_fold(root,c,2);evaluate_fold(root,c,2)
            self.assertEqual(audit_export(root,c)['test_fold'],1)
            meta=json.loads((root/'coarse/official_out_of_fold/metadata/1.json').read_text())
            self.assertEqual(meta['folds'],dict(train=[2,3,4],val=[5],test=[1]))
            self.assertEqual([p.name for p in (root/'coarse/official_out_of_fold/masks').glob('*.npy')],['1.npy'])
            ref=dict(train_folds=[2,3,4],val_folds=[5],indirect_test_fold_dependency=True,indirect_dependency_accepted=True)
            validate_refiner_reference(ref,split_id=2)
            with self.assertRaises(ValueError):validate_refiner_reference({**ref,'train_folds':[1,3,4]},split_id=2)
            with self.assertRaises(ValueError):validate_refiner_reference(ref,split_id=1)

    def test_aggregation_uses_unweighted_sample_sd_and_paired_gains(self):
        from parcel_neurofixer.cross_validation import aggregate_metrics
        cases={}
        for split,(before,after) in enumerate(zip([.5,.6,.7,.8,.9],[.51,.62,.73,.84,.95]),1):
            cases[str(split)]=dict(test_fold=FOLDS[split]['test'][0],metrics={
                side:{k:value for k in ['iou','boundary_iou','precision','recall','ap','ar']} for side,value in [('coarse',before),('refined',after)]})
        result=aggregate_metrics(cases)
        self.assertAlmostEqual(result['coarse']['iou']['mean'],.7)
        self.assertAlmostEqual(result['coarse']['iou']['std'],.15811388300841897)
        self.assertAlmostEqual(result['refined']['iou']['mean'],.73)
        self.assertAlmostEqual(result['paired_gains']['iou']['mean'],.03)
        self.assertAlmostEqual(result['paired_gains']['iou']['std'],.015811388300841896)
        with self.assertRaises(ValueError):aggregate_metrics({k:v for k,v in cases.items() if k!='5'})
        cases['5']['test_fold']=5
        with self.assertRaises(ValueError):aggregate_metrics(cases)
        cases['5']['test_fold']=4;cases['5']['metrics']['coarse']['iou']=float('nan')
        with self.assertRaises(ValueError):aggregate_metrics(cases)

    def test_global_oof_merge_preserves_child_exports_and_rejects_missing_arrays(self):
        from parcel_neurofixer.cross_validation import merge_oof,audit_global_oof,summarize
        from parcel_neurofixer.cv_visuals import generate
        from parcel_segrefiner.metrics import PairedMetrics
        from parcel_cascade.preservation import transition_counts
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);root.mkdir(exist_ok=True);c=self.fixture(root,1);cases={};proofs={}
            for split in range(1,6):
                child=root/f'cases/{split}';child.mkdir(parents=True)
                settings=self.fixture(child,split);train_fold(child,settings,split);evaluate_fold(child,settings,split)
                audit_export(child,settings);cases[str(split)]=str(child)
                paths=list((child/'coarse/official_out_of_fold').rglob('*'))
                proofs.update({str(p):digest(p) for p in paths if p.is_file()})
                pid=FOLDS[split]['test'][0];mask=np.load(child/f'coarse/official_out_of_fold/masks/{pid}.npy')
                probability=np.where(mask,.75,.25).astype(np.float32);target=np.load(child/f'inputs/targets/{pid}.npy')
                coarse_p=np.load(child/f'coarse/official_out_of_fold/probabilities/{pid}.npy')[1]
                m=PairedMetrics(2);m.update(mask,mask,target,coarse_p,probability);metrics=m.compute()
                counts=transition_counts(mask,mask,target);metrics['preservation']=counts
                save_array(child/f'refinement/evaluation/masks/{pid}.npy',mask)
                save_array(child/f'refinement/evaluation/probabilities/{pid}.npy',probability)
                save_json(child/'refinement/evaluation/per_patch.json',[dict(patch_id=pid,**counts,coarse=metrics['coarse'],refined=metrics['refined'])])
                save_json(child/'results.json',dict(status='completed',test_fold=pid,patches=1,metrics=metrics,
                    producer_checkpoint_sha256=digest(child/f'training/fold_{split}/best_checkpoint.pt'),auxiliary_refined_ap_producer_confidence=metrics['coarse']['ap']))
                files={str(p.relative_to(child)):digest(p) for p in (child/'refinement').rglob('*') if p.is_file()};files['results.json']=digest(child/'results.json')
                save_json(child/'completion.json',dict(files=files,source_sha256=digest(child/'source_provenance.json')))
            c.update(cases=cases,summary_averaging='Unweighted five-fold sample SD')
            save_json(root/'config.json',c)
            save_json(root/'selection.json',dict(seed=20261113,patches=[dict(id=i,fold=i,split=next(s for s in range(1,6) if FOLDS[s]['test']==[i])) for i in range(1,6)],random_patch_id=1))
            template=root/'code/artifact_templates/panel_style.py';template.parent.mkdir(parents=True)
            shutil.copy2(Path(__file__).resolve().parents[1]/'reports/bce_edge_panel_fold5_20261111/generate_panel.py',template)
            merge_oof(root,cases)
            self.assertEqual(audit_global_oof(root,cases)['patches'],5)
            self.assertEqual({p.stem for p in (root/'coarse/official_out_of_fold/masks').glob('*.npy')},set('12345'))
            for path,value in proofs.items():self.assertEqual(digest(path),value)
            meta=json.loads((root/'coarse/official_out_of_fold/metadata/1.json').read_text())
            self.assertEqual(meta['producer_fold'],2)
            self.assertEqual(meta['source_provenance_sha256'],digest(root/'source_provenance.json'))
            self.assertEqual(summarize(root)['patches'],5)
            generate(root)
            for name in ['tabela_medias.png','tabela_folds.png','painel_completo.png','painel_ampliado.png','painel_extremos.png','paineis_e_metricas.pdf','completion.json']:
                self.assertTrue((root/'visuals'/name).is_file(),name)
            visual= json.loads((root/'visuals/provenance.json').read_text())
            self.assertEqual(len(visual['random_patches']),5)
            self.assertEqual(visual['averaging']['std_ddof'],1)
            import os
            if os.environ.get('NEUROFUSER_CV_SMOKE_OUTPUT'):
                shutil.copytree(root/'visuals',os.environ['NEUROFUSER_CV_SMOKE_OUTPUT'],dirs_exist_ok=True)
            (root/'coarse/official_out_of_fold/masks/1.npy').unlink()
            with self.assertRaises(ValueError):audit_global_oof(root,cases)


if __name__=='__main__':unittest.main()
