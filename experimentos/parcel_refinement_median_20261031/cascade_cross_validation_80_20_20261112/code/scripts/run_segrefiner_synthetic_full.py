#!/usr/bin/env python3
"""Frozen four-mask synthetic SegRefiner training and deferred fold5 evaluation."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_cascade_synthetic_counts import read,digest,save_json,now
from scripts.run_cascade_synthetic_full import validate_full_splits,verify_test_completion


def select_source_winner(source):
    from scripts.run_segrefiner_synthetic_search import verify as verify_source,require_preflight
    from parcel_segrefiner.synthetic_search import search_candidates,verify_trial_outputs
    verify_source(source);require_preflight(source)
    if read(source/'pipeline_status.json')['status']!='completed' or read(source/'summary.json')['partial']:
        raise ValueError('Completed synthetic screening required')
    ranked=[]
    for candidate in search_candidates(read(source/'search_config.json')):
        run=source/candidate['name'];summary=read(run/'summary.json')
        verify_trial_outputs(run,summary)
        if summary['test_evaluated'] is not False:raise ValueError('Validation-only screening required')
        ranked.append((candidate,summary))
    return min(ranked,key=lambda item:(-item[1]['full_ap50_hrnet'],-item[1]['validation']['refined']['iou'],item[0]['name']))


def verify(root):
    from parcel_segrefiner.synthetic_search import verify_trial_outputs
    proof=read(root/'source_provenance.json')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen SegRefiner full source changed: '+relative)
    settings=read(root/'search_config.json');base=settings['base_config']
    inputs=read(root/'input_provenance.json')
    if digest(base['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Original SegRefiner weights changed')
    for relative,sha in inputs['files'].items():
        if digest(Path(base['coarse_run'])/relative)!=sha:raise ValueError('Training/validation input changed: '+relative)
    validate_full_splits(read(root/'split_manifest.json'))
    from parcel_cascade.strict_coarse import verify_hrnet_reference,verify_validation_cache
    verify_hrnet_reference(root)
    if (root/'validation_coarse_provenance.json').exists():verify_validation_cache(root)
    candidate,=read(root/'selection.json')['winners'];run=root/'full'/candidate['name']
    if (run/'completion.json').exists():verify_trial_outputs(run,read(run/'summary.json'))
    if (run/'test/completion.json').exists():verify_test_completion(root,run)
    if (root/'pipeline_status.json').exists():
        for job in read(root/'pipeline_status.json')['jobs']:
            artifact={'full':run/'completion.json','test':run/'test/completion.json'}.get(job['name'])
            if artifact and job['status']=='completed' and not artifact.exists():raise ValueError('Completed stage lost its audit')
    if (root/'completion.json').exists():
        final=read(root/'completion.json')
        if digest(root/'summary.json')!=final['summary_sha256'] or digest(run/'test/completion.json')!=final['test_completion_sha256']:
            raise ValueError('Final report changed')


def prepare(root,request):
    from parcel_segrefiner.synthetic_search import full_trial_config
    if (type(request['full_epochs']) is not int or request['full_epochs']<1
            or request['full_synthetic_repeats']!=4 or type(request['full_patience']) is not int or request['full_patience']<1):
        raise ValueError('Positive epochs/patience and exactly four masks required')
    if (root/'source_provenance.json').exists():
        if read(root/'search_config.json')['full_request']!=request:raise ValueError('Existing full campaign differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    source=Path(request['winner_campaign']);candidate,winner=select_source_winner(source)
    previous=read(source/'search_config.json');reference=Path(previous['source_training_run'])
    reference_proof=read(reference/'source_provenance.json')
    if digest(reference/'split_manifest.json')!=reference_proof['split_manifest_sha256']:
        raise ValueError('Reference geographic split changed')
    original=read(reference/'split_manifest.json')['rows'];screened=read(source/'split_manifest.json')
    splits=dict(train=screened['train'],val_full=screened['val_full'],val_subset=screened['val_full'],test=original['test'])
    validate_full_splits(splits)
    for key,other in [('train','train'),('val_full','val')]:
        if {r['patch_id'] for r in splits[key]}!={r['patch_id'] for r in original[other]}:
            raise ValueError('Complete geographic data required')
    base={**previous['base_config'],'validation_coarse_run':str(root/'validation_cache')}
    settings={**previous,**request,'full_request':request,'base_config':base,'selected_candidates':[candidate],
              'validation_hrnet_reference':True}
    c=full_trial_config(settings,candidate)
    if c['device']!='cuda':raise ValueError('Real GPU full training required')
    inputs=read(source/'input_provenance.json')
    if digest(base['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Screening initial weights changed')
    test_files={};previous_inputs=read(reference/'input_provenance.json')['files']
    for row in splits['test']:
        pid=row['patch_id']
        for relative in (f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',
                         f'coarse/official_out_of_fold/masks/{pid}.npy',f'coarse/official_out_of_fold/probabilities/{pid}.npy',
                         f'coarse/official_out_of_fold/metadata/{pid}.json'):
            test_files[relative]=previous_inputs[relative]
    hrnet=Path(base['coarse_run']);checkpoint=hrnet/'training/fold_1/best_checkpoint.pt';manifest=hrnet/'training/fold_1/split_manifest.json'
    if read(manifest)['folds']!=dict(train=[1,2,3],val=[4],test=[5]):raise ValueError('Fixed-split HRNet required')
    if digest(checkpoint)!=read(hrnet/'test/fold_1/metrics.json')['checkpoint_sha256']:raise ValueError('HRNet selected weights changed')
    if digest(hrnet/'code/architecture.py')!=read(hrnet/'source_provenance.json')['files']['architecture.py']:
        raise ValueError('HRNet architecture changed')
    if shutil.disk_usage(root.parent).free<10*2**30:raise OSError('At least 10 GiB free required')
    root.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_segrefiner','parcel_cascade','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(hrnet/'code/architecture.py',root/'code/architecture_hrnet.py')
    save_json(root/'validation_hrnet_reference.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
              architecture=str(root/'code/architecture_hrnet.py'),architecture_sha256=digest(root/'code/architecture_hrnet.py'),
              manifest=str(manifest),manifest_sha256=digest(manifest),epoch=read(hrnet/'training/fold_1/summary.json')['best_epoch']))
    save_json(root/'search_config.json',settings)
    save_json(root/'config.json',dict(**c,training=dict(device=c['device'],cpu_threads=c['cpu_threads'])))
    save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',inputs)
    save_json(root/'test_input_provenance.json',dict(files=test_files,arrays_verified_only_at_final_test=True))
    save_json(root/'source_selection.json',dict(summary=winner,summary_sha256=digest(source/candidate['name']/'summary.json'),
              source_provenance_sha256=digest(source/'source_provenance.json'),initialization='original_pretrained'))
    save_json(root/'selection.json',dict(winners=[candidate],metric='ap50_hrnet',selected_on_fold=4))
    script=root/'code/scripts/run_segrefiner_synthetic_full.py'
    queue=[dict(name=mode,command=[sys.executable,'-u',str(script),mode,'--root',str(root)])
           for mode in ('validation_coarses','preflight','full','test')]
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for name in ('search_config.json','config.json','split_manifest.json','input_provenance.json','test_input_provenance.json',
                 'source_selection.json','selection.json','queue.json','validation_hrnet_reference.json'):
        files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,created_at=now()))
    samples=len(splits['train'])*4
    save_json(root/'prepared.json',dict(candidate=candidate,counts={k:len(splits[k]) for k in ('train','val_full','test')},
              synthetic_masks_per_patch=4,presentations_per_mask=1,training_samples_per_epoch=samples,
              batches_per_epoch=math.ceil(samples/c['batch_size']),max_epochs=c['epochs'],patience=c['patience'],test_evaluated=False))
    print('PREPARED',read(root/'prepared.json'),flush=True)


def require_preflight(root,proof=None):
    from parcel_segrefiner.synthetic_search import full_trial_config
    settings=read(root/'search_config.json');candidate,=read(root/'selection.json')['winners']
    proof=read(root/'gpu_preflight.json') if proof is None else proof
    if (proof.get('valid') is not True or proof.get('finite') is not True or proof.get('validation_patches')!=1 or proof['candidate']!=candidate
            or proof['source_provenance_sha256']!=digest(root/'source_provenance.json')
            or proof['initial_checkpoint_sha256']!=digest(settings['base_config']['initial_checkpoint'])
            or proof['config']!=full_trial_config(settings,candidate)):
        raise ValueError('GPU preflight differs from full-training sources')
    if not math.isfinite(proof['parameter_update_l1']) or proof['parameter_update_l1']<=0:
        raise ValueError('GPU must update the denoiser')
    if candidate['image_channels']==10 and (len(proof['extra_band_updates'])!=7
            or any(not math.isfinite(v) or v<=0 for v in proof['extra_band_updates']) or not proof['original_buffers_unchanged']):
        raise ValueError('All seven extra bands must learn while preserving original RGB/mask buffers')


def preflight(root):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import synthetic_search as search
    if (root/'gpu_preflight.json').exists():require_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    settings=read(root/'search_config.json');candidate,=read(root/'selection.json')['winners'];c=search.full_trial_config(settings,candidate)
    splits=read(root/'split_manifest.json');torch.set_num_threads(c['cpu_threads'])
    import random
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=search.SegRefinerLR(c['initial_checkpoint'],'cuda',c['model_size'],c['pad_width'],image_channels=c['image_channels'])
    search.configure_stage(model,'decoder');optimizer=search.build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'],optimizer=c['optimizer'])
    rows=[row for row in splits['train'] if row['coarse_area']>=512][:c['batch_size']]
    loader=search.make_preflight_loader(rows,c);scaler=torch.amp.GradScaler('cuda',enabled=c['amp'],init_scale=c['amp_initial_scale'])
    head=next(p for name,p in model.denoise_model.named_parameters() if name.startswith('out.') and p.ndim>=2)
    before=head.detach().clone();layer=model.denoise_model.input_blocks[0][0]
    extra=layer.extra_weight.detach().clone() if c['image_channels']==10 else None
    buffers={k:v.detach().clone() for k,v in layer.named_buffers()}
    torch.cuda.reset_peak_memory_stats()
    with SummaryWriter(str(root/'tensorboard/preflight')) as writer:
        metrics,_=search.train_epoch(model,loader,optimizer,scaler,search.DenoisingLoss(0.).cuda(),c,1,writer,0)
        val=search.make_dataset(splits['val_full'][:1],c,validation=True)
        evaluation=search.probe(model,val,c,search.DenoisingLoss(0.).cuda(),writer,1)
    proof=dict(valid=True,candidate=candidate,config=c,source_provenance_sha256=digest(root/'source_provenance.json'),
               initial_checkpoint_sha256=digest(c['initial_checkpoint']),finite=bool(np.isfinite(metrics['loss'])),
               parameter_update_l1=float((head-before).abs().sum()),extra_band_updates=[] if extra is None else
               (layer.extra_weight-extra).abs().sum((0,2,3)).detach().cpu().tolist(),
               original_buffers_unchanged=all(torch.equal(v,dict(layer.named_buffers())[k]) for k,v in buffers.items()),
               peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,validation_patches=evaluation['patches'],test_evaluated=False)
    if not proof['finite'] or not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite GPU preflight')
    require_preflight(root,proof);save_json(root/'gpu_preflight.json',proof);print('GPU_PREFLIGHT',proof,flush=True)


def publish_test_report(root,candidate,training):
    from parcel_segrefiner.synthetic_search import selection_score
    run=root/'full'/candidate['name'];metrics=read(run/'test/metrics.json');scores=read(run/'test/score_comparison.json')
    splits=read(root/'split_manifest.json')
    report=dict(status='completed',candidate=candidate,best_epoch=training['best_epoch'],completed_epoch=training['completed_epoch'],
                counts={k:len(splits[k]) for k in ('train','val_full','test')},validation=training['validation'],
                test=dict(metrics=metrics,ap50_hrnet=selection_score(metrics),score_comparison=scores),
                checkpoint_sha256=training['checkpoint_sha256'],test_evaluated=True,completed_at=now())
    save_json(root/'summary.json',report)
    save_json(root/'completion.json',dict(summary_sha256=digest(root/'summary.json'),test_completion_sha256=digest(run/'test/completion.json')))
    return report


def test_selected(root):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from parcel_segrefiner import synthetic_search as search
    settings=read(root/'search_config.json');candidate,=read(root/'selection.json')['winners'];c=search.full_trial_config(settings,candidate)
    run=root/'full'/candidate['name'];training=read(run/'summary.json')
    search.verify_trial_outputs(run,training)
    if (run/'test/completion.json').exists():
        verify_test_completion(root,run)
        if (root/'summary.json').exists() and (root/'completion.json').exists():
            final=read(root/'completion.json');report=read(root/'summary.json')
            if (digest(root/'summary.json')!=final['summary_sha256'] or digest(run/'test/completion.json')!=final['test_completion_sha256']
                    or report['test']['metrics']!=read(run/'test/metrics.json')):raise ValueError('Final report changed')
            return report
        return publish_test_report(root,candidate,training)
    # Fold5 arrays and metadata are opened only after a sealed full-training result.
    for relative,sha in read(root/'test_input_provenance.json')['files'].items():
        if digest(Path(c['coarse_run'])/relative)!=sha:raise ValueError('Test input changed: '+relative)
    splits=read(root/'split_manifest.json');validate_full_splits(splits)
    if settings.get('validation_hrnet_reference'):
        reference=read(root/'validation_hrnet_reference.json');normalization=read(reference['manifest'])['normalization']
        for row in splits['test']:
            metadata=read(Path(c['coarse_run'])/f'coarse/official_out_of_fold/metadata/{row["patch_id"]}.json')
            if (metadata['folds']!=dict(train=[1,2,3],val=[4],test=[5]) or metadata['geographic_fold']!=5
                    or metadata['checkpoint_sha256']!=reference['checkpoint_sha256'] or metadata['normalization']!=normalization):
                raise ValueError('Test coarse differs from fixed HRNet checkpoint/normalization')
    torch.set_num_threads(c['cpu_threads']);device=torch.device(c['device'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=search.SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=c['image_channels'])
    model.load_state_dict(torch.load(run/'best_model.pth',map_location='cpu',weights_only=False))
    data=search.make_dataset(splits['test'],c)
    with SummaryWriter(str(root/'tensorboard/full'/candidate['name']/'test')) as writer:
        metrics=search.probe(model,data,c,search.DenoisingLoss(0.).to(device),writer,training['best_epoch'],run/'test',expected_fold=5)
    save_json(run/'test/metrics.json',metrics)
    scores=search.score_full_validation(run,data,c,output_name='test')
    if not np.isclose(scores['variants']['1']['all']['ap50'],search.selection_score(metrics),rtol=0,atol=1e-12):raise ValueError('Test hybrid AP mismatch')
    save_json(run/'test/score_comparison.json',scores)
    expected={row['patch_id'] for row in splits['test']}
    for kind in ('masks','probabilities'):
        if {int(p.stem) for p in (run/'test'/kind).glob('*.npy')}!=expected:raise ValueError('Final test coverage mismatch')
    for pid in expected:
        mask=np.load(run/f'test/masks/{pid}.npy',allow_pickle=False);probability=np.load(run/f'test/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,probability>=.5) or not np.isfinite(probability).all() or (probability<0).any() or (probability>1).any():
            raise ValueError('Invalid final mask/probability')
    files={str(p.relative_to(run/'test')):digest(p) for p in (run/'test').rglob('*') if p.is_file() and p.name!='completion.json'}
    save_json(run/'test/completion.json',dict(valid=True,checkpoint_sha256=training['checkpoint_sha256'],files=files,
              source_provenance_sha256=digest(root/'source_provenance.json')))
    report=publish_test_report(root,candidate,training)
    print('FINAL_TEST',dict(ap50_hrnet=search.selection_score(metrics),ap50_own=metrics['refined']['ap'],iou=metrics['refined']['iou']),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','verify','run','validation_coarses','preflight','full','test'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    script=root/'code/scripts/run_segrefiner_synthetic_full.py'
    if Path(__file__).resolve()!=script.resolve():os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    verify(root)
    if args.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='validation_coarses':
            from parcel_cascade.strict_coarse import generate_validation_coarses
            generate_validation_coarses(root);return
        from parcel_cascade.strict_coarse import verify_validation_cache
        verify_validation_cache(root)
        if args.mode=='preflight':preflight(root);return
        require_preflight(root)
        candidate,=read(root/'selection.json')['winners']
        if args.mode=='full':
            from parcel_segrefiner.synthetic_search import run_trial
            run_trial(root,candidate['name'],full=True)
        if args.mode=='test':test_selected(root)


if __name__=='__main__':main()
