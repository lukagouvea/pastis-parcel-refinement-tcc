#!/usr/bin/env python3
"""Frozen fold5 U-TAE transfer of the selected synthetic SegRefiner checkpoint."""
import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_cascade_synthetic_counts import read,digest,save_json,now


def collapse_utae(labels,probabilities):
    import numpy as np
    labels=np.asarray(labels);p=np.asarray(probabilities,dtype=np.float32)
    if labels.ndim!=2 or p.shape!=(20,*labels.shape) or not np.isin(labels,np.arange(20)).all():
        raise ValueError('Aligned semantic labels0–19 and twenty-channel U-TAE probabilities required')
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid U-TAE probabilities')
    total=p.sum(0)
    if not np.allclose(total,1.,atol=.002,rtol=0):raise ValueError('U-TAE class probabilities do not sum to one')
    p=p/total[None]
    return ((labels>=1)&(labels<=18)).astype(np.uint8),np.clip(p[1:19].sum(0),0,1)


def validate_metadata(row,meta):
    if (row['fold']!=5 or meta['patch_id']!=row['patch_id'] or meta['geographic_fold']!=5
            or meta['checkpoint_fold']!=1 or meta['protocol']!='official_out_of_fold'
            or meta.get('normalization_folds')!=[5]):
        raise ValueError('Existing geographic-fold5 U-TAE OOF/checkpoint1 prediction required')


def verify(root):
    proof=read(root/'source_provenance.json');c=read(root/'config.json')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen U-TAE transfer artifact changed: '+relative)
    if digest(c['checkpoint'])!=c['checkpoint_sha256']:raise ValueError('Selected SegRefiner weights changed')
    if digest(c['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('SegRefiner initialization changed')
    rows=read(root/'rows.json')
    if not rows or len({r['patch_id'] for r in rows})!=len(rows) or any(r['fold']!=5 for r in rows):
        raise ValueError('Only unique geographic-fold5 patches may be evaluated')
    for relative,sha in read(root/'data_provenance.json')['files'].items():
        if digest(Path(c['coarse_run'])/relative)!=sha:raise ValueError('Median image/encoded target changed: '+relative)


def verify_outputs(root):
    verify(root);proof=read(root/'completion.json');c=read(root/'config.json')
    if proof['checkpoint_sha256']!=c['checkpoint_sha256'] or proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):
        raise ValueError('Evaluation result no longer matches its model/source')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Evaluation output changed: '+relative)


def prepare(root,source):
    import numpy as np
    from parcel_hrnet.engine import save_array
    from scripts.run_segrefiner_synthetic_full import verify as verify_training
    from parcel_segrefiner.synthetic_search import full_trial_config,verify_trial_outputs
    if (root/'source_provenance.json').exists():verify(root);return
    allowed={'utae_source','source_utae_manifest.json'}
    if any(p.name not in allowed for p in root.iterdir()):raise ValueError('Destination must contain only staged U-TAE inputs')
    verify_training(source)
    candidate,=read(source/'selection.json')['winners'];settings=read(source/'search_config.json')
    c=full_trial_config(settings,candidate);run=source/'full'/candidate['name'];trained=read(run/'summary.json')
    verify_trial_outputs(run,trained)
    if c['image_channels']!=10 or not trained['full_training']:raise ValueError('Selected full ten-band model required')
    rows=read(source/'split_manifest.json')['test'];manifest=read(root/'source_utae_manifest.json')
    if set(manifest['patch_ids'])!={r['patch_id'] for r in rows} or len(manifest['patch_ids'])!=len(rows):
        raise ValueError('Staged U-TAE coverage differs from complete fold5')
    if any(r['fold']!=5 for r in rows):raise ValueError('Only fold5 may be evaluated')
    files={};coarse_cache=root/'coarse_cache';argmax_disagreements=0
    for relative,sha in manifest['files'].items():
        if digest(root/'utae_source'/relative)!=sha:raise ValueError('Staged U-TAE source changed: '+relative)
        files['utae_source/'+relative]=sha
    for index,row in enumerate(rows):
        pid=row['patch_id'];meta=read(root/f'utae_source/metadata/{pid}.json');validate_metadata(row,meta)
        labels=np.load(root/f'utae_source/masks/{pid}.npy',allow_pickle=False)
        probabilities=np.load(root/f'utae_source/probabilities/{pid}.npy',allow_pickle=False)
        mask,foreground=collapse_utae(labels,probabilities)
        # Hard labels were exported before FP16 quantization. Do not change them on ties.
        argmax_disagreements+=int((labels!=probabilities.argmax(0)).sum())
        output=coarse_cache/'coarse/official_out_of_fold'
        save_array(output/f'masks/{pid}.npy',mask)
        save_array(output/f'probabilities/{pid}.npy',np.stack((1-foreground,foreground)))
        save_json(output/f'metadata/{pid}.json',dict(**meta,positive_classes=list(range(1,19)),
                  conversion='original hard labels1–18; float32 renormalized sum of class probabilities1–18',
                  no_ground_truth_used=True))
        for kind,suffix in [('masks','.npy'),('probabilities','.npy'),('metadata','.json')]:
            p=output/kind/f'{pid}{suffix}';files[str(p.relative_to(root))]=digest(p)
        if (index+1)%100==0:print('CONVERTED',index+1,'/',len(rows),flush=True)
    source_inputs=read(source/'test_input_provenance.json')['files'];data_files={}
    for row in rows:
        for kind in ('images','targets'):
            relative=f'inputs/{kind}/{row["patch_id"]}.npy';expected=source_inputs[relative]
            if digest(Path(c['coarse_run'])/relative)!=expected:raise ValueError('Source input changed: '+relative)
            data_files[relative]=expected
    c.update(checkpoint=str(run/'best_model.pth'),checkpoint_sha256=trained['checkpoint_sha256'],coarse_cache=str(coarse_cache),
             training_performed=False,coarse_source='U-TAE',evaluation_fold=5)
    for name in ('parcel_segrefiner','parcel_hrnet','parcel_cascade','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(root/'config.json',c);save_json(root/'rows.json',rows);save_json(root/'data_provenance.json',dict(files=data_files))
    save_json(root/'model_provenance.json',dict(source_run=str(source),candidate=candidate,best_epoch=trained['best_epoch'],
              checkpoint_sha256=trained['checkpoint_sha256'],source_provenance_sha256=digest(source/'source_provenance.json'),
              source_training_summary_sha256=digest(run/'summary.json')))
    files.update({str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()})
    for name in ('config.json','rows.json','data_provenance.json','model_provenance.json','source_utae_manifest.json'):
        files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,initial_checkpoint_sha256=digest(c['initial_checkpoint']),created_at=now()))
    save_json(root/'prepared.json',dict(patches=len(rows),geographic_fold=5,training_performed=False,
              semantic_positive_classes=list(range(1,19)),coarse_probability='sum of normalized U-TAE classes1–18',
              hard_mask_preserved=True,fp16_argmax_disagreement_pixels=argmax_disagreements,
              checkpoint_sha256=c['checkpoint_sha256']))
    save_json(root/'status.json',dict(status='prepared',updated_at=now()))
    print('PREPARED',read(root/'prepared.json'),flush=True)


def evaluate(root):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import synthetic_search as search
    from parcel_segrefiner.data import SegRefinerDataset
    verify(root)
    if (root/'completion.json').exists():verify_outputs(root);return read(root/'summary.json')
    c=read(root/'config.json');rows=read(root/'rows.json');device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=search.SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=c['image_channels'])
    model.load_state_dict(torch.load(c['checkpoint'],map_location='cpu',weights_only=False))
    data=SegRefinerDataset(c['coarse_run'],rows,model_size=c['model_size'],pad_width=c['pad_width'],
                           temporal_mode=c.get('temporal_mode','first'),image_channels=c['image_channels'],coarse_root=c['coarse_cache'])
    with SummaryWriter(str(root/'tensorboard/evaluation')) as writer:
        metrics=search.probe(model,data,c,search.DenoisingLoss(0.).to(device),writer,0,root/'evaluation',expected_fold=5)
    save_json(root/'evaluation/metrics.json',metrics)
    scores=search.score_full_validation(root,data,c,output_name='evaluation')
    scores.pop('selected_alpha',None)
    scores['selection']='No test-time score selection; report SegRefiner scores and U-TAE scores as fixed alternatives'
    scores['score_sources']={'0':'SegRefiner','1':'U-TAE'}
    scores['bootstrap']['limitation']='Exploratory paired-patch bootstrap; does not capture all spatial dependence'
    ap=scores['variants']['1']['all']['ap50']
    if not np.isclose(ap,search.selection_score(metrics),rtol=0,atol=1e-12):raise ValueError('U-TAE-confidence AP mismatch')
    for kind in ('masks','probabilities'):
        if {int(p.stem) for p in (root/'evaluation'/kind).glob('*.npy')}!={r['patch_id'] for r in rows}:
            raise ValueError('Evaluation output coverage mismatch')
    for row in rows:
        pid=row['patch_id'];mask=np.load(root/f'evaluation/masks/{pid}.npy',allow_pickle=False)
        probability=np.load(root/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,probability>=.5) or not np.isfinite(probability).all() or (probability<0).any() or (probability>1).any():
            raise ValueError('Invalid refined probability/mask')
    result=dict(status='completed',patches=len(rows),geographic_fold=5,coarse_source='U-TAE',training_performed=False,
                checkpoint_sha256=c['checkpoint_sha256'],metrics=metrics,ap50_utae_scores=ap,
                ap50_own_scores=metrics['refined']['ap'],score_comparison=scores,completed_at=now())
    save_json(root/'summary.json',result)
    lines=['# SegRefiner sintético → coarses U-TAE, fold5','',
           f'{len(rows)} patches; checkpoint de dez bandas já treinado, sem novo ajuste. Todas as classes agrícolas1–18 positivas; margem GT→fundo e void19 ignorado.','',
           '| Métrica (%) | U-TAE | U-TAE + SegRefiner | Diferença (p.p.) |','|---|---:|---:|---:|']
    for label,key in [('IoU','iou'),('Boundary IoU','boundary_iou'),('Precisão','precision'),('Recall','recall'),('AP50 com confiança U-TAE','ap'),('AR50','ar')]:
        a=metrics['coarse'][key]*100;b=(ap if key=='ap' else metrics['refined'][key])*100
        lines.append(f'| {label} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    delta=scores['variants']['1']['delta_vs_coarse'];ci=[v*100 for v in delta['ci95']]
    lines+=['',f'AP50 com confiança própria do refinador: {100*metrics["refined"]["ap"]:.3f}%. Diferença AP50 com confiança U-TAE: {100*delta["mean"]:+.3f}p.p., IC95% bootstrap por patch[{ci[0]:+.3f}, {ci[1]:+.3f}]p.p.', '',
            'Coarses reais U-TAE OOF existentes, produtor checkpoint1; normalização histórica registrada como normalization_folds[5], preservada. União das classes agrícolas pode unir parcelas vizinhas; não foram criadas bordas usando GT. As margens artificiais do alvo são as mesmas do treino do refinador. Esta é transferência de produtor, sem escolha de pesos ou mistura de confiança no fold5.', '',
            f'Checkpoint SHA256: `{c["checkpoint_sha256"]}`. Imagens: mesmas medianas temporais de dez bandas do teste HRNet anterior.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    verify(root)
    files={str(p.relative_to(root)):digest(p) for p in (root/'evaluation').rglob('*') if p.is_file()}
    for name in ('summary.json','README.md'):files[name]=digest(root/name)
    save_json(root/'completion.json',dict(files=files,checkpoint_sha256=c['checkpoint_sha256'],source_provenance_sha256=digest(root/'source_provenance.json')))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run','verify'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--source-run',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.source_run:parser.error('--source-run required')
        prepare(root,args.source_run.resolve());return
    script=root/'code/scripts/evaluate_segrefiner_utae.py'
    if Path(__file__).resolve()!=script.resolve():os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    verify(root)
    if args.mode=='verify':
        if (root/'completion.json').exists():verify_outputs(root)
        return
    from scripts.run_hrnet import exclusive_lock
    with exclusive_lock(root/'evaluation.lock'):
        save_json(root/'status.json',dict(status='running',pid=os.getpid(),updated_at=now(),training_performed=False))
        try:
            result=evaluate(root)
            save_json(root/'status.json',dict(status='completed',completed_at=now(),training_performed=False))
            print('RESULT',dict(patches=result['patches'],ap50_utae=result['ap50_utae_scores'],iou=result['metrics']['refined']['iou']),flush=True)
        except BaseException as error:
            save_json(root/'status.json',dict(status='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
