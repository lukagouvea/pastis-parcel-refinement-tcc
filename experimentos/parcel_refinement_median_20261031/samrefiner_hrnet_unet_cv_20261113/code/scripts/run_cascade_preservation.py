#!/usr/bin/env python3
"""Cascade-only harmful-edit ablation with guarded validation selection."""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from parcel_hrnet.engine import digest,save_json
from parcel_mixed.campaign import read,seal_outputs,verify_seal,verify_test_inputs
from parcel_cascade import preservation_training as e
from parcel_cascade.preservation import PreservationLoss,evaluate

def now():return datetime.now(timezone.utc).isoformat()


def reference_edits(metrics):
    changed=metrics['confidence_diagnostics']['changed_valid_pixels']
    before=metrics['coarse']['fp']+metrics['coarse']['fn'];after=metrics['refined']['fp']+metrics['refined']['fn'];net=before-after
    if (changed+net)%2:raise ValueError('Inconsistent binary edit counts')
    fixed=(changed+net)//2;harm=changed-fixed
    return dict(valid_pixels=metrics['coarse']['valid_pixels'],changed_valid_pixels=changed,fixed_errors=fixed,introduced_errors=harm,
        net_errors_removed=net,harmful_edit_fraction=harm/changed if changed else None,original_errors=before,remaining_errors=after)


def prepare(root,request):
    if (root/'source_provenance.json').exists():
        if read(root/'config.json')['request']!=request:raise ValueError('Prepared request differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    expected=[dict(name='control',weight=0.),dict(name='preserve_025',weight=.25),dict(name='preserve_05',weight=.5),dict(name='preserve_1',weight=1.)]
    if (request['cases']!=expected or request['epochs']!=10 or request['patience']!=3
            or request['retention']!=.9 or request['margin']!=.25 or request['learning_rate']!=1e-5):
        raise ValueError('Use the predeclared four-case preservation pilot')
    from parcel_mixed.engine import verify_training
    source=Path(request['source_run']);trained=verify_training(source,'cascade');old=read(source/'config.json')
    checkpoint=source/'training/cascade/best_model.pth'
    if digest(checkpoint)!=request['warm_sha256'] or trained['best_epoch']!=2:raise ValueError('The selected80/20 Cascade baseline is required')
    if read(source/'pipeline_status.json')['status']!='completed':raise ValueError('Completed baseline source required')
    c={**old['models']['cascade'],'warm_start':str(checkpoint),'epochs':10,'patience':3,'learning_rate':1e-5,
       'name':'cascade_preservation','selection_source':'fold4_preservation_constraints'}
    splits=read(source/'split_manifest.json')
    if {k:len(v) for k,v in splits.items()}!=dict(train=1455,val=482,test=496):raise ValueError('Complete outer split1 required')
    if shutil.disk_usage(root.parent).free<15*2**30:raise OSError('At least15GiB free required')
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(request=request,base_config=c,cases=request['cases'],retention=.9,margin=.25,coarse_run=c['coarse_run'],source_run=str(source),
        existing_oof_authorized=True,indirect_test_fold_dependency=True,independent_outer_test=False)
    save_json(root/'config.json',settings)
    for name in ['split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json']:
        shutil.copy2(source/name,root/name)
    metrics=trained['validation'];save_json(root/'baseline_reference.json',dict(refined=metrics['refined'],preservation=reference_edits(metrics),
        source_validation_sha256=digest(source/'training/cascade/validation_best/metrics.json'),source_completion_sha256=digest(source/'training/cascade/completion.json')))
    # Freeze only metadata for the already-existing baseline test; no test arrays are opened.
    save_json(root/'baseline_test_reference.json',dict(source=str(source/'test/cascade'),summary_sha256=digest(source/'test/cascade/summary.json'),
        completion_sha256=digest(source/'test/cascade/completion.json')))
    for name in ['parcel_cascade','parcel_mixed','parcel_segrefiner','parcel_hrnet','parcel_unet2d','scripts','tests','configs']:
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    script=root/'code/scripts/run_cascade_preservation.py'
    def command(mode,*extra):return [sys.executable,'-u',str(script),mode,'--root',str(root),*extra]
    queue=[dict(name='preflight',command=command('preflight')),dict(name='baseline',command=command('baseline'))]
    queue.extend(dict(name='trial_'+v['name'],command=command('trial','--case',v['name'])) for v in request['cases'])
    queue.extend(dict(name=mode,command=command(mode)) for mode in ['select','test','report'])
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for name in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json','baseline_reference.json','baseline_test_reference.json','queue.json']:
        files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(checkpoint),created_at=now()))
    save_json(root/'prepared.json',dict(counts={k:len(v) for k,v in splits.items()},cases=request['cases'],maximum_epochs=10,patience=3,
        samples_per_epoch=7275,source_counts=dict(unet2d_oof=5820,synthetic_strong=1455),
        retention_minimum=.9,selection='min_new_errors_subject_to_correction_retention_and_nonregression_iou_boundary_ap',
        test_evaluated=False,automatic_test='one validation winner only, or cached baseline reuse',independent_outer_test=False))
    e.verify_campaign(root);print('PREPARED',read(root/'prepared.json'),flush=True)


def validate_preflight(root,p=None):
    p=read(root/'gpu_preflight.json') if p is None else p
    if (p.get('finite') is not True or p.get('valid') is not True or not p.get('zero_lambda_exact_bce')
            or p['source_sha256']!=digest(root/'source_provenance.json') or not p['warm_start_verified']
            or not math.isfinite(p['head_update_l1']) or p['head_update_l1']<=0
            or len(p['extra_band_updates'])!=7 or any(not math.isfinite(v) or v<=0 for v in p['extra_band_updates'])
            or set(p['sources'])!={'unet2d_oof','synthetic_strong'}):raise ValueError('GPU preservation certificate failed')


def preflight(root):
    import torch,time
    from torch.utils.data import DataLoader,Subset
    from parcel_mixed.data import MixedCascade
    from parcel_cascade.losses import CascadeLoss
    if (root/'gpu_preflight.json').exists():validate_preflight(root);return
    settings=e.verify_campaign(root);c={**settings['base_config'],'preservation_weight':1.,'preservation_margin':settings['margin']}
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    model,loss,opt,scheduler,scaler=e.components(c)
    data=MixedCascade(c['coarse_run'],read(root/'split_manifest.json')['train'],c['seed']);data.set_epoch(1)
    indices=[0,1,4,5];loader=DataLoader(Subset(data,indices),batch_size=4,num_workers=0,generator=torch.Generator().manual_seed(c['seed']))
    batch={k:v.to(c['device']) for k,v in next(iter(loader)).items() if isinstance(v,torch.Tensor)}
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',enabled=c['amp']):outputs=model(batch['image'],batch['coarse_mask'])
    original,_=CascadeLoss('bce').to(c['device'])(outputs,batch['target'],batch['valid_mask'])
    zero,_=PreservationLoss(0).to(c['device'])(outputs,batch['target'],batch['valid_mask'],batch['coarse_mask'])
    exact=bool(torch.equal(original,zero));del outputs,original,zero,batch
    head=model.final_21.weight;conv=model.feats.conv1.weight;old_head=head.detach().clone();old_extra=conv[:,[3,4,5,6,7,8,9]].detach().clone()
    # Subset has no set_epoch; a tiny forwarding wrapper preserves the trainer contract.
    class BatchSubset(Subset):
        def set_epoch(self,epoch):self.dataset.set_epoch(epoch)
    loader=DataLoader(BatchSubset(data,indices),batch_size=4,num_workers=0,generator=torch.Generator().manual_seed(c['seed']))
    torch.cuda.reset_peak_memory_stats();start=time.monotonic();optimization,_=e.optimize_epoch(model,loader,opt,scaler,loss,c,1,0);torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    val=e.validation_data(root);val.rows=val.rows[:1];val.patch_ids=val.patch_ids[:1]
    m=evaluate(model,val,loss,c)
    proof=dict(valid=True,finite=bool(all(torch.isfinite(p).all() for p in model.parameters())),zero_lambda_exact_bce=exact,warm_start_verified=True,
        source_sha256=digest(root/'source_provenance.json'),sources=[data.native(i)['metadata']['mixture_source'] for i in indices],
        head_update_l1=float((head-old_head).detach().abs().sum()),extra_band_updates=(conv[:,[3,4,5,6,7,8,9]]-old_extra).detach().abs().sum((0,2,3)).cpu().tolist(),
        optimization=optimization,batch_seconds=elapsed,validation_patch_seconds=m['seconds'],peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    validate_preflight(root,proof);save_json(root/'gpu_preflight.json',proof);print('GPU PREFLIGHT',proof,flush=True)


def test(root):
    import torch
    from parcel_cascade.data import CascadeDataset
    from parcel_segrefiner.synthetic_search import score_full_validation
    selected=e.select(root);settings=read(root/'config.json');c=settings['base_config'];run=root/'test';run.mkdir(exist_ok=True)
    if (run/'completion.json').exists():verify_seal(run,root);return read(run/'summary.json')
    ref=read(root/'baseline_test_reference.json');old=Path(ref['source'])
    if digest(old/'summary.json')!=ref['summary_sha256'] or digest(old/'completion.json')!=ref['completion_sha256']:raise ValueError('Cached baseline test changed')
    verify_seal(old,Path(settings['source_run']))
    cached=read(old/'summary.json');baseline_metrics={**cached['metrics'],'preservation':reference_edits(cached['metrics'])}
    if cached['checkpoint_sha256']!=read(root/'source_provenance.json')['warm_sha256']:raise ValueError('Cached baseline test belongs to different weights')
    verify_test_inputs(root)
    if not selected['improved']:
        result=dict(status='completed',mode='baseline_reused',selection=selected,metrics=baseline_metrics,baseline=baseline_metrics,
            checkpoint_sha256=selected['checkpoint_sha256'],primary_ap50_own=cached['primary_ap50_own'],
            auxiliary_ap50_unet2d=cached['auxiliary_ap50_unet2d'],new_test_inference=False)
    else:
        cc=e.case_config(root,selected['name']);model,criterion,*_=e.components(cc)
        model.load_state_dict(torch.load(selected['checkpoint'],map_location='cpu',weights_only=True),strict=True)
        data=CascadeDataset(c['coarse_run'],read(root/'split_manifest.json')['test'],'10bands')
        metrics=evaluate(model,data,criterion,c,selected['epoch'],output=run/'evaluation',expected_fold=5)
        scores=score_full_validation(run,data,c,output_name='evaluation');scores.pop('selected_alpha',None)
        scores['selection']='Refiner confidence primary; original U-Net2D fixed auxiliary; no test selection'
        if not np.isclose(scores['variants']['0']['all']['ap50'],metrics['refined']['ap'],rtol=0,atol=1e-12):raise ValueError('Test AP mismatch')
        for key in ['iou','boundary_iou','ap','ar','valid_pixels']:
            if not np.isclose(metrics['coarse'][key],baseline_metrics['coarse'][key],rtol=0,atol=1e-12):raise ValueError('Test baseline/input differs')
        ids={r['patch_id'] for r in data.rows}
        for kind in ['masks','probabilities']:
            if {int(p.stem) for p in (run/'evaluation'/kind).glob('*.npy')}!=ids:raise ValueError('Final test coverage mismatch')
        for pid in ids:
            mask=np.load(run/f'evaluation/masks/{pid}.npy',allow_pickle=False);p=np.load(run/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
            if not np.array_equal(mask,p>=.5) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid test mask/probability')
        result=dict(status='completed',mode='new_validation_winner',selection=selected,metrics=metrics,baseline=baseline_metrics,
            checkpoint_sha256=selected['checkpoint_sha256'],primary_ap50_own=metrics['refined']['ap'],
            auxiliary_ap50_unet2d=scores['variants']['1']['all']['ap50'],score_comparison=scores,new_test_inference=True)
    result.update(indirect_test_fold_dependency=True,independent_outer_test=False)
    save_json(run/'summary.json',result);seal_outputs(run,root,extras=['summary.json'],folders=['evaluation']);return result


def report(root):
    selected=e.select(root);verify_seal(root/'test',root);tested=read(root/'test/summary.json')
    cases={v['name']:e.verify_case(root,v['name']) for v in read(root/'config.json')['cases']}
    result=dict(status='completed',selection=selected,trials=cases,test=tested,completed_at=now(),independent_outer_test=False)
    save_json(root/'summary.json',result)
    lines=['# CascadePSP: preservação dos pixels originalmente corretos','',
        'Seleção somente no fold4: minimizar novos erros, retendo>=90%das correções úteis e sem regressão em IoU,BoundaryIoU,AP próprios. OOF existente80/20, dez bandas; dependência indireta do fold5 registrada.','',
        '| Caso | Peso | Época | Corrigidos val4 | Novos erros val4 | IoU (%) | Boundary IoU (%) | AP50 (%) |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in cases.items():
        m=r['validation'];p=m['preservation'];f=m['refined']
        lines.append(f'| {name} | {r["weight"]} | {r["best_epoch"]} | {p["fixed_errors"]} | {p["introduced_errors"]} | {100*f["iou"]:.3f} | {100*f["boundary_iou"]:.3f} | {100*f["ap"]:.3f} |')
    lines+=['',f'Selecionado: **{selected["name"]}**, época{selected["epoch"]}. '+('Houve redução de novos erros elegível na validação.' if selected['improved'] else 'Nenhum candidato superou o baseline sob as restrições; o teste anterior foi reutilizado.'),'',
        '| Resultado fold5 | Corrigidos | Novos erros | Alterados | IoU (%) | Boundary IoU (%) | AP50 próprio (%) | AR50 (%) |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in [('Baseline80/20',tested['baseline']),('Selecionado',tested['metrics'])]:
        p=m['preservation'];f=m['refined'];lines.append(f'| {name} | {p["fixed_errors"]} | {p["introduced_errors"]} | {p["changed_valid_pixels"]} | {100*f["iou"]:.3f} | {100*f["boundary_iou"]:.3f} | {100*f["ap"]:.3f} | {100*f["ar"]:.3f} |')
    lines+=['',f'AP50 auxiliar com confiança U-Net2D: {100*tested["auxiliary_ap50_unet2d"]:.3f}%. Nenhuma mistura foi escolhida pelo teste.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');seal_outputs(root,root,extras=['summary.json','README.md']);return result


def verify(root):
    e.verify_campaign(root)
    if (root/'gpu_preflight.json').exists():validate_preflight(root)
    if (root/'baseline/completion.json').exists():verify_seal(root/'baseline',root)
    for case in read(root/'config.json')['cases']:
        if (root/f'trials/{case["name"]}/completion.json').exists():e.verify_case(root,case['name'])
    if (root/'selection/completion.json').exists():e.select(root)
    if (root/'test/completion.json').exists():
        verify_seal(root/'test',root);result=read(root/'test/summary.json');chosen=e.select(root)
        if digest(chosen['checkpoint'])!=result['checkpoint_sha256']:raise ValueError('Test no longer matches selected checkpoint')
    if (root/'completion.json').exists():verify_seal(root,root)
    if (root/'pipeline_status.json').exists():
        expected=dict(preflight='gpu_preflight.json',baseline='baseline/completion.json',select='selection/completion.json',test='test/completion.json',report='completion.json')
        expected.update({'trial_'+c['name']:f'trials/{c["name"]}/completion.json' for c in read(root/'config.json')['cases']})
        for job in read(root/'pipeline_status.json')['jobs']:
            if job['status']=='completed' and not (root/expected[job['name']]).exists():raise ValueError('Completed stage certificate missing')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','verify','run','preflight','baseline','trial','select','test','report'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--case')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.config is None:parser.error('--config required')
        prepare(root,read(args.config));return
    script=root/'code/scripts/run_cascade_preservation.py'
    if Path(__file__).resolve()!=script.resolve():os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root),*(['--case',args.case] if args.case else [])])
    verify(root)
    if args.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='preflight':preflight(root);return
        validate_preflight(root)
        if args.mode=='baseline':e.baseline(root)
        elif args.mode=='trial':
            if args.case is None:parser.error('--case required')
            e.train_case(root,args.case)
        elif args.mode=='select':e.select(root)
        elif args.mode=='test':test(root)
        elif args.mode=='report':report(root)

if __name__=='__main__':main()
