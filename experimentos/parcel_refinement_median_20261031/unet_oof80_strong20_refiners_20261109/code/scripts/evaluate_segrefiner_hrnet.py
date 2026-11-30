#!/usr/bin/env python3
"""Evaluate the validation-selected synthetic-v2 SegRefiner on real HRNet fold5."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def validate_test_rows(rows,non_test_ids):
    ids=[r['patch_id'] for r in rows]
    if not rows or any(r['fold']!=5 for r in rows) or len(set(ids))!=len(ids) or set(ids)&set(non_test_ids):
        raise ValueError('Only unique, disjoint geographic-fold5 rows may be evaluated')


def validate_producer(row,meta,expected):
    if (row['fold']!=5 or meta['patch_id']!=row['patch_id'] or meta['geographic_fold']!=5
            or meta['producer_fold']!=1 or meta['folds']!=dict(train=[1,2,3],val=[4],test=[5])
            or meta['checkpoint_sha256']!=expected):raise ValueError('Pinned HRNet producer1 OOF fold5 required')


def validate_arrays(image,target,mask,classes,p):
    shape=target.shape
    if (target.ndim!=2 or image.shape!=(10,*shape) or mask.shape!=shape or classes.shape!=shape
            or p.shape!=(3,*shape) or not np.isfinite(image).all() or not np.isin(target,[0,1,2,19]).all()
            or not np.isin(mask,[0,1]).all() or not np.isin(classes,[0,1,2]).all()
            or not np.array_equal(mask,classes==1) or not np.isfinite(p).all()
            or (p<0).any() or (p>1).any() or not np.allclose(p.sum(0),1,atol=1e-5,rtol=0)):
        raise ValueError('Invalid original HRNet fold5 image/target/mask/classes/probabilities')


def verify_reference_files(c,training_proof):
    if (digest(c['initial_checkpoint'])!=training_proof['initial_checkpoint_sha256']
            or digest(Path(c['coarse_run'])/'inputs/manifest.json')!=training_proof['cached_image_manifest_sha256']):
        raise ValueError('Original initialization or temporal cache manifest changed')


def selected_training(source):
    """Verify completion, frozen math and pre-existing selection; no split arrays."""
    source=Path(source);run=source/'trials/long_60';settings=read(source/'config.json')
    summary=read(run/'summary.json');seal=read(run/'completion.json');proof=read(source/'source_provenance.json')
    checkpoint=run/'best_model.pth'
    if (read(source/'pipeline_status.json')['status']!='completed' or summary['completed_epoch']!=60
            or summary['early_stopping'] or summary.get('synthetic_generator')!='model_agnostic_v2'
            or digest(run/'summary.json')!=seal['summary_sha256'] or digest(run/'config.json')!=seal['config_sha256']
            or summary['source_provenance_sha256']!=digest(source/'source_provenance.json')
            or digest(checkpoint)!=summary['best_checkpoint_sha256']):raise ValueError('Completed selected synthetic-v2 weights required')
    for relative,sha in proof['files'].items():
        if relative.startswith('code/') or relative in ('config.json','split_manifest.json','test_data_provenance.json'):
            if digest(source/relative)!=sha:raise ValueError('Frozen training code/config changed: '+relative)
    selected=next(r for r in read(run/'history.json') if r['epoch']==summary['best_epoch'])
    if selected['score']!=summary['selection_score']:raise ValueError('Checkpoint selection does not match synthetic history')
    return settings,summary,checkpoint


def prepare(root,source):
    root=Path(root);source=Path(source)
    if (root/'source_provenance.json').exists():verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Evaluation destination must be empty')
    settings,summary,checkpoint=selected_training(source)
    splits=read(source/'split_manifest.json');rows=splits['test']
    validate_test_rows(rows,{r['patch_id'] for k in ('train','val') for r in splits[k]})
    c=read(source/'trials/long_60/config.json');cache=Path(c['coarse_run'])
    verify_reference_files(c,read(source/'source_provenance.json'))
    files={'inputs/manifest.json':digest(cache/'inputs/manifest.json')}
    expected_inputs=read(source/'test_data_provenance.json')['files']
    for index,row in enumerate(rows):
        pid=row['patch_id'];meta_rel=f'coarse/official_out_of_fold/metadata/{pid}.json';meta=read(cache/meta_rel)
        validate_producer(row,meta,settings['test_hrnet_checkpoint_sha256']);files[meta_rel]=digest(cache/meta_rel)
        arrays={}
        for kind in ('images','targets'):
            relative=f'inputs/{kind}/{pid}.npy';sha=digest(cache/relative)
            if sha!=expected_inputs[relative]:raise ValueError('Test input changed: '+relative)
            files[relative]=sha;arrays[kind]=np.load(cache/relative,allow_pickle=False)
        for kind in ('masks','classes','probabilities'):
            relative=f'coarse/official_out_of_fold/{kind}/{pid}.npy';sha=digest(cache/relative)
            if sha!=meta['artifacts_sha256'][kind]:raise ValueError('Original HRNet test export changed')
            files[relative]=sha;arrays[kind]=np.load(cache/relative,allow_pickle=False)
        validate_arrays(arrays['images'],arrays['targets'],arrays['masks'],arrays['classes'],arrays['probabilities'])
        if (index+1)%100==0:print('VERIFIED TEST',index+1,'/',len(rows),flush=True)
    c.update(checkpoint=str(checkpoint),checkpoint_sha256=summary['best_checkpoint_sha256'],checkpoint_epoch=summary['best_epoch'],
             evaluation_fold=5,coarse_source='HRNet',training_performed=False,selection='pre-existing synthetic validation best checkpoint')
    root.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    wrapper=root/'code/scripts/evaluate_segrefiner_hrnet.py'
    if wrapper.exists():raise ValueError('Do not overwrite a frozen evaluation wrapper')
    shutil.copy2(__file__,wrapper)
    save(root/'config.json',c);save(root/'rows.json',rows);save(root/'data_provenance.json',dict(files=files,arrays_opened_only_for_fold=5))
    save(root/'model_provenance.json',dict(source_run=str(source),best_epoch=summary['best_epoch'],
         checkpoint_sha256=c['checkpoint_sha256'],training_summary_sha256=digest(source/'trials/long_60/summary.json'),
         training_completion_sha256=digest(source/'trials/long_60/completion.json')))
    frozen={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for name in ('config.json','rows.json','data_provenance.json','model_provenance.json'):frozen[name]=digest(root/name)
    save(root/'source_provenance.json',dict(files=frozen,initial_checkpoint_sha256=digest(c['initial_checkpoint']),created_at=now()))
    save(root/'status.json',dict(status='prepared',patches=len(rows),evaluation_fold=5,training_performed=False,updated_at=now()))
    verify(root);print('PREPARED',len(rows),'fold5 patches,selected epoch',summary['best_epoch'],flush=True)


def verify(root,producer='HRNet'):
    root=Path(root);c=read(root/'config.json');proof=read(root/'source_provenance.json');rows=read(root/'rows.json')
    validate_test_rows(rows,set())
    if c['evaluation_fold']!=5 or c['training_performed'] or c['coarse_source']!=producer:raise ValueError('Fold5 inference-only evaluation required')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen evaluation changed: '+relative)
    if digest(c['checkpoint'])!=c['checkpoint_sha256'] or digest(c['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:
        raise ValueError('Refiner weights changed')
    inputs=read(root/'data_provenance.json')['files']
    expected={f'inputs/{kind}/{r["patch_id"]}.npy' for r in rows for kind in ('images','targets')}
    expected.add('inputs/manifest.json')
    expected|={f'coarse/official_out_of_fold/{kind}/{r["patch_id"]}.{ext}' for r in rows for kind,ext in (('masks','npy'),('classes','npy'),('probabilities','npy'),('metadata','json'))}
    if set(inputs)!=expected:raise ValueError('Unexpected non-test input paths in evaluation')
    for relative,sha in inputs.items():
        if digest(Path(c['coarse_run'])/relative)!=sha:raise ValueError('Test input changed: '+relative)


def verify_outputs(root,producer='HRNet'):
    verify(root,producer=producer);proof=read(root/'completion.json');c=read(root/'config.json')
    if proof['checkpoint_sha256']!=c['checkpoint_sha256'] or proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):
        raise ValueError('Output provenance mismatch')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Evaluation output changed: '+relative)


def evaluate(root,producer='HRNet'):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import agnostic as a
    from parcel_segrefiner.data import SegRefinerDataset
    from parcel_segrefiner.synthetic_search import score_full_validation
    verify(root,producer=producer)
    if (root/'completion.json').exists():verify_outputs(root,producer=producer);return read(root/'summary.json')
    c=read(root/'config.json');rows=read(root/'rows.json');torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=a.SegRefinerLR(c['initial_checkpoint'],c['device'],c['model_size'],c['pad_width'],image_channels=10)
    model.load_state_dict(torch.load(c['checkpoint'],map_location='cpu',weights_only=True),strict=True)
    data=SegRefinerDataset(c['coarse_run'],rows,model_size=c['model_size'],pad_width=c['pad_width'],temporal_mode=c['temporal_mode'],image_channels=10)
    with SummaryWriter(str(root/'tensorboard/evaluation')) as writer:
        metrics=a.probe(model,data,c,a.DenoisingLoss(0.).to(c['device']),writer,c['checkpoint_epoch'],root/'evaluation',expected_fold=5)
    save(root/'evaluation/metrics.json',metrics)
    scores=score_full_validation(root,data,c,output_name='evaluation') # fixed confidence alternatives0 and1 only
    scores.pop('selected_alpha',None);scores['selection']=f'No test-time selection; refiner confidence primary,{producer} confidence fixed auxiliary'
    if not np.isclose(scores['variants']['0']['all']['ap50'],metrics['refined']['ap'],rtol=0,atol=1e-12):raise ValueError('Own-score AP mismatch')
    ids={r['patch_id'] for r in rows}
    for kind in ('masks','probabilities'):
        if {int(p.stem) for p in (root/'evaluation'/kind).glob('*.npy')}!=ids:raise ValueError('Test output coverage mismatch')
    for row in rows:
        pid=row['patch_id'];mask=np.load(root/f'evaluation/masks/{pid}.npy',allow_pickle=False);p=np.load(root/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,p>=.5) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid output mask/probability')
    result=dict(status='completed',patches=len(rows),evaluation_fold=5,coarse_source=producer,checkpoint_epoch=c['checkpoint_epoch'],
        checkpoint_sha256=c['checkpoint_sha256'],training_performed=False,metrics=metrics,score_comparison=scores,
        primary_ap50_own=metrics['refined']['ap'],auxiliary_ap50_coarse=scores['variants']['1']['all']['ap50'],completed_at=now())
    result['auxiliary_ap50_hrnet' if producer=='HRNet' else 'auxiliary_ap50_unet2d']=result['auxiliary_ap50_coarse']
    save(root/'summary.json',result)
    lines=[f'# SegRefiner v2 → {producer} real,fold5','',f'{len(rows)} patches de teste; checkpoint selecionado na época{c["checkpoint_epoch"]} por validação sintética. Sem treino ou ajuste no teste.','',
           f'| Métrica (%) | {producer} | {producer} + SegRefiner v2 | Diferença (p.p.) |','|---|---:|---:|---:|']
    for label,key in [('IoU','iou'),('Boundary IoU','boundary_iou'),('Precisão','precision'),('Recall','recall'),('AP50 próprio do produtor/refinador','ap'),('AR50','ar')]:
        before=metrics['coarse'][key]*100;after=metrics['refined'][key]*100;lines.append(f'| {label} | {before:.3f} | {after:.3f} | {after-before:+.3f} |')
    lines+=['',f'AP50 auxiliar com confiança {producer} nas máscaras refinadas: {100*result["auxiliary_ap50_coarse"]:.3f}%. Não houve escolha de mistura ou de checkpoint pelo teste.',
            '', f'Mesma mediana temporal de dez bandas, alvo de parcelas com margem como fundo e void19 ignorado, mesmas regras de inferência/métricas da campanha congelada. Coarses originais {producer} produtor1: treino1–3,val4,test5.','',f'Checkpoint SHA256: `{c["checkpoint_sha256"]}`.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    verify(root,producer=producer)
    outputs={str(p.relative_to(root)):digest(p) for p in (root/'evaluation').rglob('*') if p.is_file()}
    for name in ('summary.json','README.md'):outputs[name]=digest(root/name)
    save(root/'completion.json',dict(files=outputs,checkpoint_sha256=c['checkpoint_sha256'],source_provenance_sha256=digest(root/'source_provenance.json')))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--source-run',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.source_run is None:parser.error('--source-run required')
        prepare(root,args.source_run.resolve());return
    script=root/'code/scripts/evaluate_segrefiner_hrnet.py'
    if Path(__file__).resolve()!=script:os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    sys.path.insert(0,str(root/'code'));verify(root)
    if args.mode=='verify':
        if (root/'completion.json').exists():verify_outputs(root)
        return
    from scripts.run_hrnet import exclusive_lock
    with exclusive_lock(root/'evaluation.lock'):
        save(root/'status.json',dict(status='running',pid=os.getpid(),evaluation_fold=5,training_performed=False,updated_at=now()))
        try:
            result=evaluate(root);save(root/'status.json',dict(status='completed',completed_at=now(),evaluation_fold=5,training_performed=False))
            print('RESULT',dict(iou=result['metrics']['refined']['iou'],ap50_own=result['primary_ap50_own'],patches=result['patches']),flush=True)
        except BaseException as exc:
            save(root/'status.json',dict(status='failed',error=repr(exc),updated_at=now()));raise


if __name__=='__main__':main()
