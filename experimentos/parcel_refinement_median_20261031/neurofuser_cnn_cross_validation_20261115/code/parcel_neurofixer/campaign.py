"""Frozen NeuroFuser training and held-out coarse export; fixed Cascade evaluation."""
import csv
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from parcel_hrnet.data import FOLDS
from parcel_hrnet.engine import datasets_for,digest,make_loader,save_json
from parcel_unet2d.engine import make_model,setup,run_epoch,train_fold,evaluate_fold
from scripts.run_hrnet import exclusive_lock,verify_sources,verify_inputs,now
from scripts.run_unet2d import validate_oof_arrays
from parcel_cascade.folds import fold_spec

MODEL='neurofuser_basic_cnn'
SUPPORTED_MODELS=(MODEL,'neurofuser_basic_vit')
REVISION='9462835bb69dae53423b2982de0bc9250c77e238'
METRICS=('iou','boundary_iou','precision','recall','ap','ar')


def read(path):return json.loads(Path(path).read_text())


def prepare(root,project,baseline,model=MODEL,split_id=1,refiner_root=None):
    folds=fold_spec(split_id)
    if model not in SUPPORTED_MODELS:raise ValueError('Unsupported NeuroFuser architecture')
    root,project,baseline=map(Path,(root,project,baseline))
    if (root/'source_provenance.json').exists():
        saved=read(root/'config.json')
        if saved['model']!=model or saved.get('split_id',1)!=split_id:raise ValueError('Experiment architecture/split changed')
        verify_sources(root);verify_inputs(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New experiment directory required')
    c=read(baseline/'config.json')
    c.pop('refiner_reference',None);c.pop('base_width',None)
    c.update(model=model,folds=[split_id],split_id=split_id,latent_dim=128,upstream_revision=REVISION)
    if model=='neurofuser_basic_vit':c['patch_size']=8
    refroot=Path(refiner_root) if refiner_root is not None else baseline.parent/'cascade_mixed_losses_20261111/cases/bce_edge'
    refconfig=read(refroot/'config.json');refsummary=read(refroot/'training/summary.json')
    parts=read(refroot/'split_manifest.json')
    if ({r['fold'] for r in parts['train']}!=set(folds['train']) or {r['fold'] for r in parts['val']}!=set(folds['val'])
        or {r['fold'] for r in parts['test']}!=set(folds['test'])
        or refconfig['training']['loss']!='bce_edge' or not refsummary['warm_start_verified']):
        raise ValueError('Wrong Cascade training protocol')
    checkpoint=refroot/'training/best_model.pth'
    if digest(checkpoint)!=refsummary['best_checkpoint_sha256']:raise ValueError('Cascade selected weights changed')
    c['refiner_reference']=dict(root=str(refroot),checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
        initial_checkpoint=refconfig['training']['initial_checkpoint'],initial_checkpoint_sha256=digest(refconfig['training']['initial_checkpoint']),
        best_epoch=refsummary['best_epoch'],train_folds=folds['train'],val_folds=folds['val'],indirect_test_fold_dependency=True,
        indirect_dependency_accepted=True,independent_outer_test=False,
        config_sha256=digest(refroot/'config.json'),split_sha256=digest(refroot/'split_manifest.json'),summary_sha256=digest(refroot/'training/summary.json'))
    validate_refiner_reference(c['refiner_reference'],split_id)
    root.mkdir(parents=True,exist_ok=True)
    for name in ['parcel_neurofixer','neurofixer','parcel_unet2d','parcel_hrnet','parcel_cascade','parcel_segrefiner','parcel_mixed','parcel_samrefiner','scripts','tests','configs']:
        shutil.copytree(project/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    templates=root/'code/reports/bce_edge_panel_fold5_20261111';templates.mkdir(parents=True)
    for name in ['generate_panel.py','generate_metrics.py']:
        shutil.copy2(project/'reports/bce_edge_panel_fold5_20261111'/name,templates/name)
    (root/'inputs').symlink_to(c['source_cache'])
    save_json(root/'config.json',c)
    save_json(root/'input_provenance.json',dict(manifest_sha256=digest(root/'inputs/manifest.json'),source_cache=c['source_cache'],producer_predictions_used=False))
    save_json(root/'source_provenance.json',dict(created_at=now(),config_sha256=digest(root/'config.json'),upstream_revision=REVISION,
        files={str(p.relative_to(root/'code')):digest(p) for p in (root/'code').rglob('*') if p.is_file()}))
    verify_sources(root);verify_inputs(root)
    data,manifest=datasets_for(root,c,split_id)
    if sum(len(d) for d in data.values())!=2433:raise ValueError('Complete2433-patch split required')
    save_json(root/'prepared.json',dict(model=model,split=manifest,upstream_revision=REVISION,created_at=now(),
        pretrained=False,whole_oof_dataset=False,test_export_patches=len(data['test']),refiner_pending_confirmation=False))


def audit_export(root,c,write=True):
    split_id=c.get('split_id',1);folds=fold_spec(split_id);test_fold=folds['test'][0]
    model=c.get('model',MODEL)
    if model not in SUPPORTED_MODELS:raise ValueError('Unsupported NeuroFuser architecture')
    root=Path(root);data,split=datasets_for(root,c,split_id,c.get('max_samples'))
    base=root/'coarse/official_out_of_fold';expected={r['patch_id']:r for r in data['test'].rows}
    checkpoint=root/f'training/fold_{split_id}/best_checkpoint.pt';sha=digest(checkpoint)
    summary=read(root/f'training/fold_{split_id}/summary.json');report=read(root/f'test/fold_{split_id}/metrics.json')
    if summary['model']!=model or report['model']!=model or summary['checkpoint_sha256']!=sha or report['checkpoint_sha256']!=sha:
        raise ValueError('Producer identity/weights changed')
    if (summary['epochs']!=c['epochs'] or summary['best_epoch']!=report['best_epoch'] or summary['fold']!=split_id
        or report['fold']!=split_id):raise ValueError('Incomplete/changed selected training')
    for kind,ext in [('masks','npy'),('classes','npy'),('probabilities','npy'),('metadata','json')]:
        if {int(p.stem) for p in (base/kind).glob('*.'+ext)}!=set(expected):raise ValueError('Held-out coverage mismatch: '+kind)
    for pid,row in expected.items():
        meta=read(base/f'metadata/{pid}.json')
        if (meta.get('model')!=model or meta['patch_id']!=pid or meta['geographic_fold']!=test_fold or meta['folds']!=folds
            or meta['producer_fold']!=split_id or meta['epoch']!=summary['best_epoch'] or meta['checkpoint_sha256']!=sha
            or meta['normalization']!=split['normalization'] or meta['temporal_mode']!='median'
            or meta['source_dates']!=row['dates'] or meta['source_provenance_sha256']!=digest(root/'source_provenance.json')):
            raise ValueError('Invalid held-out producer metadata')
        arrays={kind:np.load(base/kind/f'{pid}.npy',allow_pickle=False) for kind in ['masks','classes','probabilities']}
        for kind in arrays:
            if digest(base/kind/f'{pid}.npy')!=meta['artifacts_sha256'][kind]:raise ValueError('Coarse checksum mismatch')
        shape=np.load(root/f'inputs/targets/{pid}.npy',mmap_mode='r',allow_pickle=False).shape
        validate_oof_arrays(arrays['masks'],arrays['classes'],arrays['probabilities'],shape)
    result=dict(valid=True,model=model,patches=len(expected),producer_fold=split_id,test_fold=test_fold,train_folds=folds['train'],validation_fold=folds['val'][0],
        checkpoint_sha256=sha,selected_epoch=summary['best_epoch'],whole_oof_dataset=False,completed_at=now())
    if write:save_json(root/'coarse/provenance_audit.json',result)
    return result


def validate_refiner_reference(reference,split_id=1):
    folds=fold_spec(split_id)
    if (not reference or reference.get('train_folds')!=folds['train'] or reference.get('val_folds')!=folds['val']
        or reference.get('indirect_test_fold_dependency') not in (True,False)
        or (reference.get('indirect_test_fold_dependency') and reference.get('indirect_dependency_accepted') is not True)):
        raise ValueError('Cascade must match this split and exclude its test fold directly; indirect dependency requires explicit acceptance')


def benchmark(root,c):
    split_id=c.get('split_id',1)
    setup(c);torch.cuda.reset_peak_memory_stats();model=make_model(c).to(c['device'])
    data,_=datasets_for(root,c,split_id,16)
    opt=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);before=model.head.weight.detach().clone()
    samples=[]
    for epoch in [1,2]:
        samples.append(run_epoch(model,make_loader(data['train'],c,True,torch.Generator().manual_seed(epoch)),c,optimizer=opt,epoch=epoch)[0])
    train=run_epoch(model,make_loader(data['train'],c,False,torch.Generator()),c)[0]
    val=run_epoch(model,make_loader(data['val'],c,False,torch.Generator()),c)[0]
    if torch.equal(before,model.head.weight) or not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Invalid GPU optimizer preflight')
    full,_=datasets_for(root,c,split_id)
    epoch_seconds=len(full['train'])*(samples[-1]['seconds']+train['seconds'])/16+len(full['val'])*val['seconds']/16
    report=dict(valid=True,parameters=sum(p.numel() for p in model.parameters()),peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        head_update_l1=float((before-model.head.weight).abs().sum().detach()),measurements=samples,train_evaluation=train,validation=val,
        estimated_epoch_seconds=epoch_seconds,estimated_training_seconds=epoch_seconds*c['epochs'],
        source_sha256=digest(root/'source_provenance.json'),production_weights_reused=False,created_at=now())
    save_json(root/'benchmark.json',report);print('GPU PREFLIGHT',json.dumps(report),flush=True)


def refine(root,c):
    split_id=c.get('split_id',1);folds=fold_spec(split_id);test_fold=folds['test'][0]
    ref=c.get('refiner_reference')
    if ref is None:return False
    validate_refiner_reference(ref,split_id)
    refroot=Path(ref['root'])
    for rel,key in [('config.json','config_sha256'),('split_manifest.json','split_sha256'),('training/summary.json','summary_sha256')]:
        if digest(refroot/rel)!=ref[key]:raise ValueError('Cascade provenance changed')
    from parcel_mixed.campaign import verify_seal
    verify_seal(refroot/'training',refroot)
    checkpoint=Path(ref['checkpoint'])
    if digest(checkpoint)!=ref['checkpoint_sha256']:raise ValueError('Cascade checkpoint changed')
    if digest(ref['initial_checkpoint'])!=ref['initial_checkpoint_sha256']:raise ValueError('Upstream Cascade checkpoint changed')
    from parcel_cascade.model import build_model
    from parcel_cascade.data import CascadeDataset
    from parcel_cascade.preservation import evaluate
    from parcel_mixed.producer_training import DiagnosticBCE
    audit_export(root,c)
    model=build_model(ref['initial_checkpoint'],'10bands',c['device'])
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    datasets,_=datasets_for(root,c,split_id);rows=datasets['test'].rows
    cfg=dict(device=c['device'],amp=True,boundary_tolerance_pixels=2)
    metrics=evaluate(model,CascadeDataset(root,rows,'10bands'),DiagnosticBCE('bce_edge'),cfg,
        output=root/'refinement/evaluation',expected_fold=test_fold)
    from parcel_hrnet.metrics import object_ap_ar
    aux=[]
    for row in rows:
        pid=row['patch_id'];target=np.load(root/f'inputs/targets/{pid}.npy');valid=target!=19
        mask=np.load(root/f'refinement/evaluation/masks/{pid}.npy');prob=np.load(root/f'coarse/official_out_of_fold/probabilities/{pid}.npy')[1]
        aux.append(object_ap_ar((mask==1)&valid,(target==1)&valid,prob)[0])
    result=dict(status='completed',producer_model=c['model'],split_id=split_id,test_fold=test_fold,patches=len(rows),metrics=metrics,auxiliary_refined_ap_producer_confidence=float(np.mean(aux)),
        refiner=ref,producer_checkpoint_sha256=digest(root/f'training/fold_{split_id}/best_checkpoint.pt'),completed_at=now())
    save_json(root/'results.json',result)
    report(root,result);return True


def report(root,result):
    c=read(root/'config.json');folds=fold_spec(c.get('split_id',1));test_fold=folds['test'][0]
    label={'neurofuser_basic_cnn':'NeuroFuser CNN','neurofuser_basic_vit':'NeuroFuser ViT'}[c['model']]
    metrics=result['metrics'];headers=['Etapa','IoU','Boundary IoU','Precision','Recall','AP50','AR50']
    values=[]
    for side,title in [('coarse',label),('refined',label+' + CascadePSP')]:
        values.append([title]+[f'{metrics[side][k]*100:.3f}' for k in METRICS])
    values.append(['Diferença (p.p.)']+[f'{metrics["gains"][k]*100:+.3f}' for k in METRICS])
    path=root/'report';path.mkdir(exist_ok=True)
    with (path/'metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(headers);writer.writerows(values)
    text=f'# {label} — teste fold{test_fold}\n\nTreino folds{folds["train"]}; validação{folds["val"]}; teste{folds["test"]}. Checkpoint selecionado exclusivamente pela IoU de validação.\n\n'
    text+='| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n'
    text+='\n'.join('| '+' | '.join(row)+' |' for row in values)+'\n\n'
    text+='AP50 usa a confiança do modelo que produziu cada máscara. AP50 após refinamento com confiança fixa do segmentador: '+f'{result["auxiliary_refined_ap_producer_confidence"]*100:.3f}%.\n\n'
    text+='Checkpoint Cascade e dependências: `'+json.dumps(result['refiner'],ensure_ascii=False)+'`.\n\n'
    text+='Alterações de pixels válidos: `'+json.dumps(metrics['preservation'],ensure_ascii=False)+'`.\n'
    (path/'README.md').write_text(text)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(13,2.8));ax.axis('off');ax.set_title(label+f' · fold {test_fold} · antes e depois do CascadePSP',pad=20)
    table=ax.table(cellText=values,colLabels=headers,cellLoc='center',loc='center',colWidths=[.30]+[.115]*6)
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d8dee7')
        if row==0:cell.set_facecolor('#18344c');cell.set_text_props(color='white',weight='bold')
        else:cell.set_facecolor('#f0f5f8' if row%2 else 'white')
    fig.savefig(path/'metrics.png',dpi=180,bbox_inches='tight');plt.close(fig)


def pipeline(root,c):
    split_id=c.get('split_id',1)
    with exclusive_lock(root/'pipeline.lock'):
        verify_sources(root);verify_inputs(root)
        if not (root/'benchmark.json').exists():
            save_json(root/'status.json',dict(phase='benchmark',updated_at=now()));benchmark(root,c)
        if read(root/'benchmark.json')['source_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Preflight source changed')
        for phase,fn in [('training',train_fold),('export',evaluate_fold)]:
            save_json(root/'status.json',dict(phase=phase,updated_at=now()))
            fn(root,c,split_id);gc.collect();torch.cuda.empty_cache()
        audit_export(root,c)
        save_json(root/'status.json',dict(phase='refinement',updated_at=now()))
        if refine(root,c):
            files={str(p.relative_to(root)):digest(p) for folder in ['report','refinement'] for p in (root/folder).rglob('*') if p.is_file()}
            files['results.json']=digest(root/'results.json')
            save_json(root/'completion.json',dict(status='completed',files=files,source_sha256=digest(root/'source_provenance.json'),completed_at=now()))
            save_json(root/'status.json',dict(phase='completed',updated_at=now()))
        else:save_json(root/'status.json',dict(phase='cnn_complete_awaiting_confirmed_refiner',updated_at=now()))
