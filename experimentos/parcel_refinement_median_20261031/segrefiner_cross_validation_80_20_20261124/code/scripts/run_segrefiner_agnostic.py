#!/usr/bin/env python3
"""Synthetic-only producer-agnostic selection: early stopping versus sixty epochs."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_cascade_synthetic_counts import read,digest,save_json,now


def prepare(root,request):
    from parcel_segrefiner.agnostic import case_config,prepare_validation_bank,verify_campaign
    if (root/'source_provenance.json').exists():
        if read(root/'config.json')['request']!=request:raise ValueError('Existing experiment differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    from parcel_segrefiner.epoch_logging import validate_cases
    execution_mode=validate_cases(request)
    from parcel_segrefiner.synthetic_v2 import VERSION,policy
    generator=request.get('synthetic_generator','legacy')
    if generator not in ('legacy',VERSION):raise ValueError('Unknown synthetic generator')
    base=read(ROOT/request['base_config_file'])['base_config']
    base.update(image_channels=10,synthetic_repeats=4,synthetic_identity_probability=.1,training_source='synthetic',
                learning_rate=request['learning_rate'],encoder_learning_rate=request['learning_rate']*.1,
                initial_stage='decoder',unfreeze_on_plateau=False,texture_weight=0.,weight_decay=0.,optimizer='adamw',amp_initial_scale=1024.)
    if generator==VERSION:
        if request['validation_identity_probability']!=.05 or request['stress_seed']==request['validation_seed']:
            raise ValueError('Separate bank seeds and5% identity required for v2')
        base.update(synthetic_generator=VERSION,synthetic_policy=policy(),synthetic_identity_probability=.05)
    if 'epoch_logging' in request:base['epoch_logging']=request['epoch_logging']
    if request['image_channels']!=10 or request['synthetic_repeats']!=4 or base['temporal_mode']!='median':
        raise ValueError('Ten-band median / four-corruption setup required')
    if digest(base['initial_checkpoint'])!=request['initial_checkpoint_sha256']:raise ValueError('Original SegRefiner checkpoint changed')
    cache=Path(base['coarse_run']);manifest=read(cache/'inputs/manifest.json')
    if manifest['temporal_mode']!='median':raise ValueError('Median input cache required')
    all_rows=manifest['rows'];splits={key:[{k:r[k] for k in ('patch_id','fold','dates')} for r in all_rows if r['fold'] in folds]
                                      for key,folds in [('train',(1,2,3)),('val',(4,)),('test',(5,))]}
    if {k:len(v) for k,v in splits.items()}!=dict(train=1455,val=482,test=496):raise ValueError('Full fixed geographic split required')
    if shutil.disk_usage(root.parent).free<15*2**30:raise OSError('At least15GiB free required')
    by_id={r['patch_id']:r for r in all_rows};inputs={};test_inputs={}
    for key in ('train','val','test'):
        for row in splits[key]:
            pid=row['patch_id']
            for kind,hash_key in [('images','image_sha256'),('targets','target_sha256')]:
                relative=f'inputs/{kind}/{pid}.npy';expected=by_id[pid][hash_key]
                if key=='test':test_inputs[relative]=expected
                else:
                    if digest(cache/relative)!=expected:raise ValueError('Cached image/target changed: '+relative)
                    inputs[relative]=expected
    settings={**request,'request':request,'base_config':base}
    root.mkdir(parents=True,exist_ok=True);save_json(root/'config.json',settings);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(files=inputs,producer_predictions_accessed=False))
    save_json(root/'test_data_provenance.json',dict(files=test_inputs,arrays_accessed_only_after_all_training_cases=True,
              automatic_test_evaluation=execution_mode=='paired'))
    prepare_validation_bank(root)
    from parcel_segrefiner.epoch_logging import prepare_train_monitor
    prepare_train_monitor(root)
    for case in settings['cases']:case_config(root,case['name'])
    for name in ('parcel_segrefiner','parcel_hrnet','parcel_cascade','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    script=root/'code/scripts/run_segrefiner_agnostic.py'
    def command(mode,*args):return [sys.executable,'-u',str(script),mode,'--root',str(root),*args]
    queue=[dict(name='preflight',command=command('preflight'))]
    queue.extend(dict(name=c['name'],command=command('trial','--case',c['name'])) for c in settings['cases'])
    if execution_mode=='paired':queue.append(dict(name='final_comparison',command=command('test')))
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for name in ('validation_bank','stress_bank','train_monitor_bank'):
        files.update({str(p.relative_to(root)):digest(p) for p in (root/name).rglob('*') if p.is_file()})
    for name in ('config.json','split_manifest.json','input_provenance.json','test_data_provenance.json','queue.json'):files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,initial_checkpoint_sha256=request['initial_checkpoint_sha256'],
              cached_image_manifest_sha256=digest(cache/'inputs/manifest.json'),created_at=now()))
    save_json(root/'prepared.json',dict(cases=settings['cases'],counts={k:len(v) for k,v in splits.items()},
              training_samples_per_epoch=5820,batches_per_epoch=1940,validation_source='fixed_synthetic_bank',
              validation_operations=read(root/'validation_bank/manifest.json')['operations'],selection_metric=settings['selection_metric'],
              producer_predictions_used_for_training_or_selection=False,test_evaluated=False,execution_mode=execution_mode,
              epoch_logging_policy=base.get('epoch_logging'),automatic_test_evaluation=execution_mode=='paired'))
    verify_campaign(root);print('PREPARED',read(root/'prepared.json'),flush=True)


def verify(root):
    from parcel_segrefiner.agnostic import verify_campaign,verify_case
    verify_campaign(root);settings=read(root/'config.json')
    for case in settings['cases']:
        if (root/'trials'/case['name']/'completion.json').exists():verify_case(root,case['name'])
    if (root/'comparison_completion.json').exists():verify_comparison(root)
    if (root/'pipeline_status.json').exists():
        for job in read(root/'pipeline_status.json')['jobs']:
            if job['status']!='completed':continue
            if job['name'] in ('early_stop','long_60') and not (root/'trials'/job['name']/'completion.json').exists():
                raise ValueError('Completed training lost its seal')
            if job['name']=='final_comparison' and not (root/'comparison_completion.json').exists():raise ValueError('Final comparison audit missing')


def validate_preflight(root,proof=None):
    proof=read(root/'gpu_preflight.json') if proof is None else proof
    if (proof.get('valid') is not True or proof.get('finite') is not True
            or proof['source_provenance_sha256']!=digest(root/'source_provenance.json')
            or proof['validation_bank_sha256']!=digest(root/'validation_bank/manifest.json')
            or not proof['original_buffers_unchanged']):raise ValueError('GPU preflight source/finite checks failed')
    if read(root/'config.json')['base_config'].get('epoch_logging') is not None:
        if (proof.get('epoch_monitoring_finite') is not True or proof.get('monitor_rng_unchanged') is not True
                or proof.get('monitoring_patches')!=dict(train=1,validation=1)):
            raise ValueError('GPU matched-monitoring checks failed')
    if not math.isfinite(proof['head_update_l1']) or proof['head_update_l1']<=0:raise ValueError('Denoiser must update')
    if len(proof['extra_band_updates'])!=7 or any(not math.isfinite(v) or v<=0 for v in proof['extra_band_updates']):
        raise ValueError('All seven added bands must learn')


def preflight_loader(root,c,rows):
    if c.get('synthetic_generator')=='model_agnostic_v2':
        from torch.utils.data import DataLoader
        from parcel_segrefiner.agnostic import training_dataset
        data=training_dataset(root,c,rows);data.set_epoch(1)
        return DataLoader(data,batch_size=c['batch_size'],shuffle=False,num_workers=0)
    from parcel_segrefiner.synthetic_search import make_preflight_loader
    return make_preflight_loader(rows,c)


def preflight(root):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import agnostic as a
    if (root/'gpu_preflight.json').exists():validate_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    c=a.case_config(root,read(root/'config.json')['cases'][0]['name']);splits=read(root/'split_manifest.json');torch.set_num_threads(c['cpu_threads']);a.seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[]
    for row in splits['train']:
        target=np.load(Path(c['coarse_run'])/f'inputs/targets/{row["patch_id"]}.npy',allow_pickle=False)
        if (target==1).sum()>=512:rows.append(row)
        if len(rows)==c['batch_size']:break
    loader=preflight_loader(root,c,rows)
    model=a.SegRefinerLR(c['initial_checkpoint'],'cuda',c['model_size'],c['pad_width'],image_channels=10)
    a.configure_stage(model,'decoder');a.seed(c['seed'])
    opt=a.build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],0.,optimizer='adamw')
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'],init_scale=c['amp_initial_scale']);loss=a.DenoisingLoss(0.).cuda()
    head=next(p for name,p in model.denoise_model.named_parameters() if name.startswith('out.') and p.ndim>=2)
    old=head.detach().clone();layer=model.denoise_model.input_blocks[0][0];extra=layer.extra_weight.detach().clone()
    buffers={k:v.detach().clone() for k,v in layer.named_buffers()};torch.cuda.reset_peak_memory_stats()
    val_row=next(r for r in splits['val'] if np.load(root/f'validation_bank/masks/{r["patch_id"]}.npy').any())
    if c.get('synthetic_generator')=='model_agnostic_v2':
        from parcel_segrefiner.synthetic_v2_data import validation_dataset as v2_validation
        val=v2_validation(root)
        index=next(i for i,row in enumerate(val.rows) if row['patch_id']==val_row['patch_id'])
        val.base.rows=[val.base.rows[index]];val.base.patch_ids=[val_row['patch_id']]
        val.rows=val.base.rows;val.patch_ids=val.base.patch_ids
    else:val=a.FixedSyntheticValidation(a.base_dataset(root,[val_row]),root/'validation_bank')
    with SummaryWriter(str(root/'tensorboard/preflight')) as writer:
        optimization,_=a.train_epoch(model,loader,opt,scaler,loss,c,1,writer,0)
        result=a.probe(model,val,c,loss,writer,1,expected_fold=c['splits']['val'][0])
    monitor_proof={}
    if c.get('epoch_logging') is not None:
        from torch.utils.data import Subset
        from parcel_segrefiner.epoch_logging import training_monitor_dataset,evaluate_monitor
        cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
        train_loss=evaluate_monitor(model,Subset(training_monitor_dataset(root),[0]),c,loss)
        val_loss=evaluate_monitor(model,val,c,loss)
        monitor_proof=dict(epoch_monitoring_finite=bool(all(np.isfinite(m['loss']) for m in (train_loss,val_loss))),
            monitor_rng_unchanged=bool(torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())),
            monitoring_patches=dict(train=train_loss['patches'],validation=val_loss['patches']),
            monitoring_losses=dict(train=train_loss['loss'],validation=val_loss['loss']))
    proof=dict(valid=True,finite=bool(np.isfinite(optimization['loss'])),head_update_l1=float((head-old).detach().abs().sum()),
               extra_band_updates=(layer.extra_weight-extra).detach().abs().sum((0,2,3)).cpu().tolist(),
               original_buffers_unchanged=all(torch.equal(v,dict(layer.named_buffers())[k]) for k,v in buffers.items()),
               source_provenance_sha256=digest(root/'source_provenance.json'),validation_bank_sha256=digest(root/'validation_bank/manifest.json'),
               peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,synthetic_validation_patches=result['patches'],
               producer_predictions_accessed=False,test_evaluated=False,**monitor_proof)
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite preflight parameters')
    validate_preflight(root,proof);save_json(root/'gpu_preflight.json',proof);print('PREFLIGHT',proof,flush=True)


def require_both(root):
    from parcel_segrefiner.agnostic import verify_case
    if any(not (root/'trials'/name/'completion.json').exists() for name in ('early_stop','long_60')):
        raise ValueError('Both synthetic training cases must finish before test access')
    return {name:verify_case(root,name) for name in ('early_stop','long_60')}


def test_inputs(root):
    import numpy as np
    require_both(root);settings=read(root/'config.json');cache=Path(settings['base_config']['coarse_run'])
    path=root/'test_input_provenance.json'
    if path.exists():
        proof=read(path)
        if proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Test source changed')
        for relative,sha in proof['files'].items():
            if digest(cache/relative)!=sha:raise ValueError('Test input changed: '+relative)
        return proof
    files={}
    for relative,sha in read(root/'test_data_provenance.json')['files'].items():
        if digest(cache/relative)!=sha:raise ValueError('Test image/target changed')
        files[relative]=sha
    for row in read(root/'split_manifest.json')['test']:
        pid=row['patch_id'];relative=f'coarse/official_out_of_fold/metadata/{pid}.json';meta=read(cache/relative)
        if (meta['patch_id']!=pid or meta['geographic_fold']!=5 or meta['producer_fold']!=1
                or meta['folds']!=dict(train=[1,2,3],val=[4],test=[5])
                or meta['checkpoint_sha256']!=settings['test_hrnet_checkpoint_sha256']):raise ValueError('Fixed HRNet test provenance required')
        files[relative]=digest(cache/relative);arrays={}
        for kind in ('masks','classes','probabilities'):
            relative=f'coarse/official_out_of_fold/{kind}/{pid}.npy';sha=meta['artifacts_sha256'][kind]
            if digest(cache/relative)!=sha:raise ValueError('HRNet test artifact changed')
            files[relative]=sha;arrays[kind]=np.load(cache/relative,allow_pickle=False)
        p=arrays['probabilities'];mask=arrays['masks'];classes=arrays['classes']
        if (not np.isin(classes,[0,1,2]).all() or not np.array_equal(mask,classes==1) or p.shape!=(3,*mask.shape)
                or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(0),1,atol=1e-5)):
            raise ValueError('Invalid HRNet test mask/probabilities')
    proof=dict(files=files,source_provenance_sha256=digest(root/'source_provenance.json'),
               cases_completed_before_test={n:digest(root/'trials'/n/'completion.json') for n in ('early_stop','long_60')},created_at=now())
    save_json(path,proof);return proof


def endpoints(root,summaries):
    return {'early_best':dict(case='early_stop',kind='best',epoch=summaries['early_stop']['best_epoch']),
            'long_last':dict(case='long_60',kind='last',epoch=summaries['long_60']['completed_epoch']),
            'long_best':dict(case='long_60',kind='best',epoch=summaries['long_60']['best_epoch'])}


def evaluate_endpoint(root,label,endpoint):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import agnostic as a
    from parcel_segrefiner.data import SegRefinerDataset
    from parcel_segrefiner.synthetic_search import score_full_validation
    c=a.case_config(root,endpoint['case']);checkpoint=root/'trials'/endpoint['case']/f'{endpoint["kind"]}_model.pth'
    out=root/'test'/label;seal=out/'completion.json'
    if seal.exists():
        proof=read(seal)
        if (proof['checkpoint_sha256']!=digest(checkpoint) or proof['test_input_provenance_sha256']!=digest(root/'test_input_provenance.json')
                or proof['source_provenance_sha256']!=digest(root/'source_provenance.json')):raise ValueError('Endpoint provenance changed')
        for relative,sha in proof['files'].items():
            if digest(out/relative)!=sha:raise ValueError('Endpoint output changed')
        return read(out/'summary.json')
    device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=a.SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=10)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False))
    rows=read(root/'split_manifest.json')['test'];data=SegRefinerDataset(c['coarse_run'],rows,model_size=c['model_size'],pad_width=c['pad_width'],
                                                                 temporal_mode=c.get('temporal_mode','first'),image_channels=10)
    with SummaryWriter(str(root/'tensorboard/test'/label)) as writer:
        m=a.probe(model,data,c,a.DenoisingLoss(0.).to(device),writer,endpoint['epoch'],out,expected_fold=5)
    save_json(out/'metrics.json',m);scores=score_full_validation(root,data,c,output_name='test/'+label)
    scores.pop('selected_alpha',None);scores['selection']='No test-time selection: own scores primary, HRNet scores auxiliary'
    if not np.isclose(scores['variants']['0']['all']['ap50'],m['refined']['ap'],rtol=0,atol=1e-12):raise ValueError('Own-score AP mismatch')
    for kind in ('masks','probabilities'):
        if {int(p.stem) for p in (out/kind).glob('*.npy')}!={r['patch_id'] for r in rows}:raise ValueError('Endpoint test coverage mismatch')
    for row in rows:
        pid=row['patch_id'];mask=np.load(out/f'masks/{pid}.npy');p=np.load(out/f'probabilities/{pid}.npy')
        if not np.array_equal(mask,p>=.5) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid endpoint probabilities')
    result=dict(endpoint=label,**endpoint,checkpoint_sha256=digest(checkpoint),metrics=m,score_comparison=scores,
                primary_ap50_own=m['refined']['ap'],auxiliary_ap50_hrnet=scores['variants']['1']['all']['ap50'])
    save_json(out/'summary.json',result)
    files={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='completion.json'}
    save_json(seal,dict(files=files,checkpoint_sha256=digest(checkpoint),test_input_provenance_sha256=digest(root/'test_input_provenance.json'),
                       source_provenance_sha256=digest(root/'source_provenance.json')))
    return result


def verify_comparison(root):
    require_both(root);test_inputs(root);proof=read(root/'comparison_completion.json')
    if proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Comparison source changed')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Comparison artifact changed')


def final_comparison(root):
    import numpy as np
    summaries=require_both(root);test_inputs(root)
    if (root/'comparison_completion.json').exists():verify_comparison(root);return read(root/'summary.json')
    results={label:evaluate_endpoint(root,label,ep) for label,ep in endpoints(root,summaries).items()}
    baseline=results['early_best']['metrics']['coarse']
    for result in results.values():
        for key in ('iou','boundary_iou','precision','recall','ap','ar','valid_pixels'):
            if not np.isclose(result['metrics']['coarse'][key],baseline[key],rtol=0,atol=1e-12):raise ValueError('Endpoints used different HRNet baseline')
    result=dict(status='completed',patches=len(read(root/'split_manifest.json')['test']),cases=summaries,endpoints=results,
                hrnet=baseline,primary_endpoints=['early_best','long_last'],auxiliary_endpoint='long_best',
                training_source='synthetic',validation_source='synthetic',selection_metric='mean_iou_boundary_iou',
                primary_ap_confidence='refiner_own',test_evaluated=True,completed_at=now())
    save_json(root/'summary.json',result)
    lines=['# SegRefiner agnóstico: early stopping versus60 épocas','',
           'Treino e seleção exclusivamente com coarses sintéticas. Teste comum: fold5 com coarses reais HRNet. AP próprio é primário; AP com confiança HRNet é auxiliar, sem seleção no teste.','',
           '| Modelo | Época dos pesos | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) | AP50 HRNet auxiliar (%) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
           f'| HRNet | referência | {baseline["iou"]*100:.3f} | {baseline["boundary_iou"]*100:.3f} | {baseline["precision"]*100:.3f} | {baseline["recall"]*100:.3f} | {baseline["ap"]*100:.3f} | {baseline["ar"]*100:.3f} | {baseline["ap"]*100:.3f} |']
    for label,r in results.items():
        m=r['metrics']['refined'];values=[m[k]*100 for k in ('iou','boundary_iou','precision','recall','ap','ar')]+[r['auxiliary_ap50_hrnet']*100]
        lines.append('| '+label+' | '+str(r['epoch'])+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(root)):digest(p) for p in (root/'test').rglob('*') if p.is_file()}
    for name in ('summary.json','README.md','test_input_provenance.json'):files[name]=digest(root/name)
    save_json(root/'comparison_completion.json',dict(files=files,source_provenance_sha256=digest(root/'source_provenance.json')))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run','verify','preflight','trial','test'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--case')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    script=root/'code/scripts/run_segrefiner_agnostic.py'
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
        if args.mode=='trial':
            from parcel_segrefiner.agnostic import train_case
            train_case(root,args.case)
        if args.mode=='test':final_comparison(root)


if __name__=='__main__':main()
