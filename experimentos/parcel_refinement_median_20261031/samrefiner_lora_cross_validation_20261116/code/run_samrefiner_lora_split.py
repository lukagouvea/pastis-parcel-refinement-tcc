"""Split-aware SAMRefiner++/GT-ranking CV worker with a sealed transfer stage."""
import argparse,copy,json,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

BASE=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')
SAM=BASE/'samrefiner_hrnet_unet_cv_20261113'
CNN=BASE/'neurofuser_cnn_cross_validation_20261115'
SAMCNN=BASE/'samrefiner_neurofuser_cnn_cv_20261116'
sys.path.insert(0,str(SAM/'code'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from iou_lora import IoULoRA,ranking_loss,candidate_geometry,geometry_score
from parcel_samrefiner.backend import Backend,probability_from_logits
from parcel_samrefiner.campaign import verify,selected,rgb,now
from parcel_cascade.data import CascadeDataset
from parcel_cascade.folds import fold_spec
from parcel_cascade.preservation import transition_counts
from parcel_segrefiner.metrics import PairedMetrics
from parcel_hrnet.metrics import object_ap_ar
from parcel_hrnet.engine import digest,save_json,save_array
from parcel_mixed.campaign import seal_outputs,verify_seal
from scripts.run_hrnet import exclusive_lock

SPLIT=1
def partition():return fold_spec(SPLIT)

PRODUCERS=['hrnet','unet2d'];CASES=['coarse_rank','gt_rank'];METRICS=['iou','boundary_iou','precision','recall','ap','ar']
def read(p):return json.loads(Path(p).read_text())
def status(root,phase,**fields):
    value=dict(status='running',phase=phase,updated_at=now(),**fields)
    save_json(root/'status.json',value);print(value,flush=True)

def verify_sources(root):
    proof=read(root/'source_provenance.json')
    for p,h in proof['files'].items():
        if digest(p)!=h:raise ValueError('Frozen source changed: '+p)
    return read(root/'config.json')

def prepare(root):
    verify(SAM);params=selected(SAM,SPLIT);parts=partition()
    assert params['backbone']=='vit_b' and params['iterations']==1
    config=dict(model='SAMRefiner_IoU_LoRA',split_id=SPLIT,train_folds=parts['train'],val_fold=parts['val'][0],test_fold=parts['test'][0],
        producers=PRODUCERS,conditional_producer_probability={'hrnet':.5,'unet2d':.5},rank=4,alpha=1.,margin=.02,
        optimizer='SGD',momentum=.9,weight_decay=5e-4,batch_size=5,seed=42,learning_rates=[.001,.01,.1],
        max_epochs=20,patience=5,train_prompts='box only',evaluation_prompts='original multi-prompt',params=params,
        variants={'coarse_rank':'coarse-IoU ranking, original-style self-supervision','gt_rank':'GT-IoU ranking, supervised adaptation'},
        independent_outer_test=False,indirect_test_fold_dependency=True,neurofuser_seen_during_training=False,
        selection=f'Mean IoU and BoundaryIoU over HRNet/U-Net2D validation fold{parts["val"][0]}; epoch0 included; no NeuroFuser access before selection',
        ties='Equal target-IoU candidates do not contribute a ranking constraint',cache='Only last-layer input/features and candidate statistics; no image embeddings')
    if (root/'config.json').exists():assert read(root/'config.json')==config;verify_sources(root);return
    save_json(root/'config.json',config)
    files=[Path(__file__),Path(__file__).with_name('iou_lora.py'),root/'config.json',SAM/'config.json',SAM/'selection.json',SAM/'source_provenance.json']
    save_json(root/'source_provenance.json',dict(created_at=now(),files={str(p):digest(p) for p in files}))

def dataset(root,part,producer):
    config=read(SAM/'config.json');rows=read(SAM/'splits.json')[str(SPLIT)][part]
    return CascadeDataset(config['producers'][producer],rows,'rgb')

def audited_sample(data,index,proof):
    row=data.rows[index];pid=row['patch_id']
    for rel in [f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'coarse/official_out_of_fold/masks/{pid}.npy',f'coarse/official_out_of_fold/probabilities/{pid}.npy']:
        assert digest(data.root/rel)==proof[rel],rel
    return data.native(index)

@torch.inference_mode()
def candidates(backend,encoding,coarse,params,box_only=False):
    image,embeddings=encoding;captured={}
    last=backend.model.mask_decoder.iou_prediction_head.layers[-1]
    def hook(module,args,output):
        captured['features']=args[0].detach().cpu().numpy().copy()[0]
        captured['scores']=output.detach().cpu().numpy().copy()[0]
    handle=last.register_forward_hook(hook)
    try:
        current=torch.as_tensor(np.asarray(coarse,dtype=np.uint8)[None],device='cuda')
        inputs,_=backend.prompts(image,current,embeddings,backend.resize,use_point=not box_only,use_box=True,
            use_mask=not box_only,add_neg=not box_only,margin=0.,gamma=params['gamma'],strength=params['strength'])
        output=backend.model.forward_with_image_embeddings(embeddings,[inputs],multimask_output=True)[0]
        logits=output['masks'][0].float().cpu().numpy().copy()
        assert logits.shape==(3,128,128) and np.isfinite(logits).all()
        assert np.array_equal(output['iou_predictions'][0].cpu().numpy(),captured['scores'][1:])
        return dict(logits=logits,**captured)
    finally:handle.remove()

def reusable_train_record(source,row):
    path=Path(source)/f'cache/train/{row["patch_id"]}.json'
    if not path.exists():return None
    proof=read(path)
    if proof.get('part')!='train' or proof.get('fold')!=row['fold'] or proof.get('patch_id')!=row['patch_id']:
        raise ValueError('Only matching box-only training records may be reused')
    blob=path.with_suffix('.npz')
    if digest(blob)!=proof['sha256'] or proof['source_sha256']!=digest(Path(source)/'source_provenance.json'):
        raise ValueError('Reused feature identity changed')
    return blob,proof

def reuse_train_cache(root,sources):
    c=verify_sources(root);records=[]
    for source in sources:
        old=read(source/'config.json')
        if old['train_prompts']!='box only' or old['params']['backbone']!=c['params']['backbone'] or old['params']['gamma']!=c['params']['gamma']:
            raise ValueError('Incompatible training feature source')
    for row in read(SAM/'splits.json')[str(SPLIT)]['train']:
        destination=root/f'cache/train/{row["patch_id"]}.npz';meta=destination.with_suffix('.json')
        if meta.exists():continue
        for source in sources:
            old=reusable_train_record(source,row)
            if old is None:continue
            blob,proof=old;destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists() or destination.is_symlink():destination.unlink()
            destination.symlink_to(blob.resolve())
            save_json(meta,dict(patch_id=row['patch_id'],fold=row['fold'],part='train',sha256=proof['sha256'],
                source_sha256=digest(root/'source_provenance.json'),reused_from=str(blob),reused_metadata_sha256=digest(blob.with_suffix('.json'))))
            records.append(row['patch_id']);break
    if records:save_json(root/'cache/reuse.json',dict(patches=records,sources=[str(p) for p in sources],rule='Same frozen SAM, same patch, box-only deterministic training features; no adapter reuse'))

def collect(root):
    c=verify_sources(root)
    if (root/'cache/completion.json').exists():verify_seal(root/'cache',root);return
    backend=Backend(SAM,'vit_b');proofs=read(SAM/'cache_provenance.json')
    base=backend.model.mask_decoder.iou_prediction_head.layers[-1]
    torch.save({k:v.detach().cpu() for k,v in base.state_dict().items()},root/'base_layer.pt')
    total=0;began=time.monotonic();reuse_verified=False
    for part in ['train','val']:
        datasets={p:dataset(root,part,p) for p in PRODUCERS};data=datasets['hrnet'];count=len(data)
        assert {r['fold'] for r in data.rows}<=set(partition()[part])
        for index,row in enumerate(data.rows):
            path=root/f'cache/{part}/{row["patch_id"]}.npz';proof_path=path.with_suffix('.json')
            if proof_path.exists():
                old=read(proof_path);assert old['sha256']==digest(path);total+=1
                if old.get('reused_from') and not reuse_verified:
                    samples={p:audited_sample(datasets[p],index,proofs[p]) for p in PRODUCERS};encoding=backend.encode(rgb(samples['hrnet']))
                    with np.load(path,allow_pickle=False) as cached:
                        for j,p in enumerate(PRODUCERS):
                            out=candidates(backend,encoding,samples[p]['coarse_mask'].numpy(),c['params'],box_only=True)
                            assert np.array_equal(out['features'],cached['features'][j]) and np.array_equal(out['scores'],cached['scores'][j]),'Reused box features differ'
                    reuse_verified=True
                continue
            samples={p:audited_sample(datasets[p],index,proofs[p]) for p in PRODUCERS}
            assert np.array_equal(samples['hrnet']['image'],samples['unet2d']['image'])
            encoding=backend.encode(rgb(samples['hrnet']));items=[]
            for p,s in samples.items():
                out=candidates(backend,encoding,s['coarse_mask'].numpy(),c['params'],box_only=part=='train')
                counts,quality=candidate_geometry(out['logits']>0,s['encoded_target'])
                coarse=s['coarse_mask'].numpy().astype(bool);valid=s['encoded_target']!=19
                coarse_quality=[]
                for mask in out['logits']>0:
                    a=mask&valid;b=coarse&valid
                    coarse_quality.append(float((a&b).sum()/max(int((a|b).sum()),1)) if valid.any() else float('nan'))
                items.append(dict(features=out['features'],scores=out['scores'],gt_quality=quality,coarse_quality=np.array(coarse_quality),counts=counts))
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,**{k:np.stack([item[k] for item in items]) for k in items[0]})
            save_json(proof_path,dict(patch_id=row['patch_id'],fold=row['fold'],part=part,sha256=digest(path),source_sha256=digest(root/'source_provenance.json')))
            total+=1
            if (index+1)%25==0 or index+1==count:status(root,'cache_'+part,patches_in_part=index+1,total_in_part=count,images_cached=total,elapsed_seconds=time.monotonic()-began)
    # Actual GPU invariant: modifying the IoU head changes scores, never masks.
    sample=dataset(root,'val','hrnet').native(0);encoding=backend.encode(rgb(sample))
    before=candidates(backend,encoding,sample['coarse_mask'].numpy(),c['params'])
    adapter=IoULoRA(base).to('cuda');backend.model.mask_decoder.iou_prediction_head.layers[-1]=adapter
    with torch.no_grad():adapter.B.fill_(.1)
    after=candidates(backend,encoding,sample['coarse_mask'].numpy(),c['params'])
    assert np.array_equal(before['logits'],after['logits']) and not np.array_equal(before['scores'],after['scores'])
    save_json(root/'preflight.json',dict(candidate_logits_bitwise_unchanged=True,only_adapter_trainable=True,
        trainable_parameters=sum(p.numel() for p in adapter.parameters() if p.requires_grad),small_cache_only=True,reused_training_features_bitwise_verified=reuse_verified,
        source_sha256=digest(root/'source_provenance.json')))
    seal_outputs(root/'cache',root,extras=['reuse.json'] if (root/'cache/reuse.json').exists() else [],folders=['train','val'])

def arrays(root,part):
    files=sorted((root/f'cache/{part}').glob('*.npz'))
    expected=len(read(SAM/'splits.json')[str(SPLIT)][part]);assert len(files)==expected
    records=[]
    for p in files:
        with np.load(p,allow_pickle=False) as a:records.append({k:a[k].copy() for k in a.files})
    return {k:np.concatenate([r[k] for r in records],axis=0) for k in records[0]}

def adapter_scores(model,features,scores):
    return scores+F.linear(F.linear(features,model.A),model.B)*(model.alpha/model.rank)

def validation(array,scores):
    choices=scores[:,1:].argmax(1);producers=np.tile(np.arange(2),len(choices)//2)
    return float(np.mean([geometry_score(array['counts'][producers==p],choices[producers==p]) for p in range(2)]))

def fit(root):
    c=verify_sources(root);verify_seal(root/'cache',root)
    if (root/'selection/completion.json').exists():verify_seal(root/'selection',root);return
    torch.set_num_threads(4)
    train=arrays(root,'train');val=arrays(root,'val')
    x=torch.from_numpy(train['features']).float();scores=torch.from_numpy(train['scores']).float()
    vx=torch.from_numpy(val['features']).float();vs=torch.from_numpy(val['scores']).float()
    layer=torch.nn.Linear(x.shape[1],4);layer.load_state_dict(torch.load(root/'base_layer.pt',weights_only=True))
    torch.manual_seed(c['seed']);initial=IoULoRA(copy.deepcopy(layer)).adapter_state()
    own=val['scores'][:,1:].argmax(1);oracle=val['gt_quality'].argmax(1)
    diag=dict(mean_patch_iou_current=float(np.nanmean(val['gt_quality'][np.arange(len(own)),own])),
        mean_patch_iou_best_of_three=float(np.nanmean(np.nanmax(val['gt_quality'],axis=1))),
        current_geometry=validation(val,val['scores']),oracle_local_iou_geometry=validation(val,np.concatenate([np.zeros((len(oracle),1)),val['gt_quality']],axis=1)),
        oracle_used_for_selection=False,fold=partition()['val'][0],patches=len(own)//2)
    save_json(root/'validation_diagnostic.json',diag)
    winners={}
    for case in CASES:
        quality=torch.from_numpy(train['coarse_quality' if case=='coarse_rank' else 'gt_quality']).float()
        valid=torch.isfinite(quality).all(1);xx=x[valid];ss=scores[valid];yy=quality[valid]
        trial_summaries=[];winner=None
        for lr in c['learning_rates']:
            model=IoULoRA(copy.deepcopy(layer));model.load_adapter(initial)
            optimizer=torch.optim.SGD([model.A,model.B],lr=lr,momentum=c['momentum'],weight_decay=c['weight_decay'])
            rng=torch.Generator().manual_seed(c['seed']);best_score=validation(val,val['scores']);best_epoch=0;best_state=model.adapter_state();history=[];stale=0
            for epoch in range(1,c['max_epochs']+1):
                order=torch.randperm(len(xx),generator=rng);losses=[]
                for indices in order.split(c['batch_size']):
                    loss=ranking_loss(adapter_scores(model,xx[indices],ss[indices])[:,1:],yy[indices],c['margin'])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite ranking loss')
                    optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
                with torch.no_grad():prediction=adapter_scores(model,vx,vs).numpy()
                score=validation(val,prediction);changed=int((prediction[:,1:].argmax(1)!=own).sum())
                history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_geometry=score,validation_changed_choices=changed))
                if score>best_score+1e-12:best_score=score;best_epoch=epoch;best_state=model.adapter_state();stale=0
                else:stale+=1
                if stale>=c['patience']:break
            trial=root/f'training/{case}/lr_{lr:g}';trial.mkdir(parents=True,exist_ok=True)
            torch.save(best_state,trial/'best_adapter.pt')
            final_delta=float((model.A.detach()-initial['A']).square().sum()+(model.B.detach()-initial['B']).square().sum())
            assert final_delta>0,'Adapter did not train'
            result=dict(case=case,learning_rate=lr,best_epoch=best_epoch,completed_epochs=epoch,best_validation_geometry=best_score,
                final_adapter_squared_change=final_delta,history=history,checkpoint=str(trial/'best_adapter.pt'),checkpoint_sha256=digest(trial/'best_adapter.pt'))
            save_json(trial/'summary.json',result);trial_summaries.append(result)
            key=(best_score,-best_epoch,-lr)
            if winner is None or key>winner[0]:winner=(key,result)
        chosen=winner[1];winners[case]={k:v for k,v in chosen.items() if k!='history'}
        save_json(root/f'training/{case}/trials.json',trial_summaries)
    save_json(root/'selection/selected.json',dict(variants=winners,selection_fold=partition()['val'][0],test_fold=partition()['test'][0],
        validation_baseline_geometry=diag['current_geometry'],neurofuser_accessed=False,source_sha256=digest(root/'source_provenance.json')))
    seal_outputs(root/'selection',root,extras=['selected.json'])
    status(root,'selection_completed',selected={k:dict(epoch=v['best_epoch'],lr=v['learning_rate'],validation_geometry=v['best_validation_geometry']) for k,v in winners.items()})

def evaluate(root):
    c=verify_sources(root);verify_seal(root/'selection',root)
    selection=read(root/'selection/selected.json');assert selection['neurofuser_accessed'] is False
    if (root/'summary.json').exists():verify_seal(root,root);return
    # This is the first access to the held-out NeuroFuser outputs in the campaign.
    cnn_summary=read(CNN/'summary.json');cnn_root=Path(cnn_summary['folds'][str(SPLIT)]['root'])
    cnn_base=cnn_summary['folds'][str(SPLIT)]['result'];cnn_sam=read(SAMCNN/f'test/split_{SPLIT}/neurofuser_cnn/summary.json')
    sam_base=read(SAM/'summary.json')['folds'][str(SPLIT)]['tests']
    export_proof={str(p):digest(p) for p in [CNN/'summary.json',SAMCNN/'summary.json',cnn_root/'results.json',cnn_root/'config.json',root/'selection/selected.json']}
    save_json(root/'transfer_input_provenance.json',dict(selection_frozen_before_access=True,files=export_proof))
    rows=read(SAM/'splits.json')[str(SPLIT)]['test'];assert len(rows)=={1:496,2:487,3:494,4:474,5:482}[SPLIT] and {r['fold'] for r in rows}==set(partition()['test'])
    datasets={p:dataset(root,'test',p) for p in PRODUCERS}
    datasets['neurofuser_cnn']=CascadeDataset(CNN,rows,'rgb');proofs=read(SAM/'cache_provenance.json')
    backend=Backend(SAM,'vit_b');layer=backend.model.mask_decoder.iou_prediction_head.layers[-1]
    adapters={}
    for case,t in selection['variants'].items():
        assert digest(t['checkpoint'])==t['checkpoint_sha256'];m=IoULoRA(copy.deepcopy(layer).cpu())
        m.load_adapter(torch.load(t['checkpoint'],weights_only=True));adapters[case]=m.eval()
    meters={case:{p:PairedMetrics(2) for p in datasets} for case in [*CASES,'baseline']}
    records={case:{p:[] for p in datasets} for case in CASES};totals={case:{p:{} for p in datasets} for case in CASES}
    auxiliaries={case:{p:[] for p in datasets} for case in CASES};changed_choices={case:{p:0 for p in datasets} for case in CASES}
    selected_sha=digest(root/'selection/selected.json');began=time.monotonic()
    for index,row in enumerate(rows):
        samples={p:audited_sample(datasets[p],index,proofs[p]) for p in PRODUCERS}
        pid=row['patch_id'];meta=read(CNN/f'coarse/official_out_of_fold/metadata/{pid}.json')
        assert meta['folds']==partition() and meta['geographic_fold']==partition()['test'][0] and meta['producer_fold']==SPLIT
        assert meta['checkpoint_sha256']==cnn_base['producer_checkpoint_sha256']
        for kind in ['masks','classes','probabilities']:
            assert digest(CNN/f'coarse/official_out_of_fold/{kind}/{pid}.npy')==meta['artifacts_sha256'][kind]
        for kind in ['images','targets']:
            rel=f'inputs/{kind}/{pid}.npy';assert digest(CNN/rel)==proofs['hrnet'][rel]
        samples['neurofuser_cnn']=datasets['neurofuser_cnn'].native(index)
        encoding=backend.encode(rgb(samples['hrnet']))
        for p,s in samples.items():
            out=candidates(backend,encoding,s['coarse_mask'].numpy(),c['params'])
            base_choice=int(out['scores'][1:].argmax());coarse=s['coarse_mask'].numpy();target=s['encoded_target'];coarse_prob=s['coarse_probability']
            base_prob=probability_from_logits(out['logits'][base_choice]);base_mask=out['logits'][base_choice]>0
            meters['baseline'][p].update(coarse,base_mask,target,coarse_prob,base_prob)
            # Original inference parity is checked patch-by-patch before reporting LoRA gains.
            reference=(SAMCNN/f'test/split_{SPLIT}/neurofuser_cnn' if p=='neurofuser_cnn' else SAM/f'test/split_{SPLIT}/{p}')/'evaluation'
            assert np.array_equal(base_mask,np.load(reference/f'masks/{pid}.npy',allow_pickle=False))
            assert np.array_equal(base_prob,np.load(reference/f'probabilities/{pid}.npy',allow_pickle=False))
            for case,model in adapters.items():
                with torch.no_grad():scores=adapter_scores(model,torch.from_numpy(out['features'][None]),torch.from_numpy(out['scores'][None])).numpy()[0,1:]
                choice=int(scores.argmax());changed_choices[case][p]+=int(choice!=base_choice)
                prob=probability_from_logits(out['logits'][choice]);mask=out['logits'][choice]>0
                meter=meters[case][p];meter.update(coarse,mask,target,coarse_prob,prob)
                patch=PairedMetrics(2);patch.update(coarse,mask,target,coarse_prob,prob);m=patch.compute();transition=transition_counts(coarse,mask,target)
                for k,v in transition.items():
                    if k!='harmful_edit_fraction':totals[case][p][k]=totals[case][p].get(k,0)+v
                valid=target!=19;auxiliaries[case][p].append(object_ap_ar(mask&valid,(target==1)&valid,coarse_prob)[0])
                dest=root/f'test/{case}/{p}/evaluation'
                save_array(dest/f'masks/{pid}.npy',mask.astype(np.uint8));save_array(dest/f'probabilities/{pid}.npy',prob)
                records[case][p].append(dict(patch_id=pid,fold=partition()['test'][0],baseline_candidate=base_choice,adapted_candidate=choice,
                    coarse=m['coarse'],refined=m['refined'],**transition))
        if (index+1)%25==0 or index+1==len(rows):status(root,'test_and_transfer',processed=index+1,total=len(rows),elapsed_seconds=time.monotonic()-began)
    results={}
    for case in CASES:
        tests={}
        for p in datasets:
            expected=cnn_base if p=='neurofuser_cnn' else sam_base[p];baseline=cnn_sam if p=='neurofuser_cnn' else sam_base[p]
            bm=meters['baseline'][p].compute()
            for k in METRICS:
                assert abs(bm['coarse'][k]-expected['metrics']['coarse'][k])<1e-12,(p,k,'coarse parity')
                assert abs(bm['refined'][k]-baseline['metrics']['refined'][k])<1e-12,(p,k,'SAM parity')
            metrics=meters[case][p].compute();pres=totals[case][p];pres['harmful_edit_fraction']=pres['introduced_errors']/max(pres['changed_valid_pixels'],1);metrics['preservation']=pres
            t=selection['variants'][case];result=dict(status='completed',model='SAMRefiner_LoRA_'+case,producer=p,split_id=SPLIT,evaluation_fold=partition()['test'][0],patches=len(rows),
                metrics=metrics,baseline_sam_metrics=bm,primary_ap50_own=metrics['refined']['ap'],auxiliary_ap50_producer=float(np.mean(auxiliaries[case][p])),
                checkpoint_sha256=t['checkpoint_sha256'],checkpoint_epoch=t['best_epoch'],learning_rate=t['learning_rate'],training=t,
                selected_candidate_changes_vs_sam=changed_choices[case][p],selection_sha256=selected_sha,params=c['params'],independent_outer_test=False)
            dest=root/f'test/{case}/{p}';save_json(dest/'evaluation/per_patch.json',records[case][p]);save_json(dest/'summary.json',result)
            seal_outputs(dest,root,extras=['summary.json'],folders=['evaluation']);tests[p]=result
        results[case]=dict(tests=tests,training=selection['variants'][case])
    for p,h in export_proof.items():assert digest(p)==h
    save_json(root/'summary.json',dict(status='completed',split_id=SPLIT,test_fold=partition()['test'][0],train_folds=partition()['train'],val_fold=partition()['val'][0],
        variants=results,selection=selection,validation_diagnostic=read(root/'validation_diagnostic.json'),
        independent_outer_test=False,neurofuser_seen_during_training=False,completed_at=now()))
    seal_outputs(root,root,extras=['summary.json','config.json','selection/selected.json','validation_diagnostic.json','preflight.json','transfer_input_provenance.json'])

def main():
    global SPLIT
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--mode',choices=['run','cache','fit','evaluate'],default='run');parser.add_argument('--split',type=int,choices=range(1,6),default=1);parser.add_argument('--reuse-root',type=Path,action='append',default=[]);a=parser.parse_args();SPLIT=a.split
    root=a.root;root.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(root/'controller.lock'):
        try:
            prepare(root)
            if a.mode in ['run','cache']:reuse_train_cache(root,a.reuse_root)
            if a.mode in ['run','cache']:collect(root)
            if a.mode in ['run','fit']:fit(root)
            if a.mode in ['run','evaluate']:evaluate(root)
            if a.mode=='run':save_json(root/'status.json',dict(status='completed',phase='metrics_ready',completed_at=now()));print('COMPLETED',flush=True)
        except BaseException as e:
            save_json(root/'status.json',dict(status='failed',error=str(e),traceback=traceback.format_exc(),updated_at=now()));raise

if __name__=='__main__':main()
