from datetime import datetime,timezone
import itertools
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from scipy import ndimage

from parcel_hrnet.engine import digest,save_json,save_array
from parcel_cascade.data import CascadeDataset
from parcel_cascade.preservation import transition_counts
from parcel_cascade.folds import fold_spec
from parcel_segrefiner.metrics import PairedMetrics
from parcel_hrnet.metrics import object_ap_ar
from parcel_mixed.campaign import read,seal_outputs,verify_seal
from .backend import Backend

PRODUCERS=('hrnet','unet2d')
BACKBONES=('vit_b','vit_h')
METRICS=('iou','boundary_iou','precision','recall','ap','ar')


def grid():return [dict(strength=s,gamma=g,iterations=i) for s,g,i in itertools.product([8.,30.,60.],[1.,4.],[1,3,5])]
def name(p):return f's{p["strength"]:g}_g{p["gamma"]:g}_i{p["iterations"]}'
def now():return datetime.now(timezone.utc).isoformat()


class Geometry:
    def __init__(self):self.inter=self.union=self.binter=self.bunion=0
    def update(self,prediction,target):
        valid=target!=19;pred=np.asarray(prediction,dtype=bool)&valid;truth=(target==1)&valid
        self.inter+=int((pred&truth).sum());self.union+=int((pred|truth).sum())
        def band(m):
            edge=m&~ndimage.binary_erosion(m,structure=np.ones((3,3)));edge&=valid
            return ndimage.binary_dilation(edge,structure=np.ones((3,3)),iterations=2)&valid
        a,b=band(pred),band(truth);self.binter+=int((a&b).sum());self.bunion+=int((a|b).sum())
    def compute(self):return dict(iou=self.inter/max(self.union,1),boundary_iou=self.binter/max(self.bunion,1))


def pick(rows):
    if not rows:raise ValueError('Completed grid required')
    for row in rows:
        if set(row['metrics'])!=set(PRODUCERS):raise ValueError('Both producers required')
        values=[row['metrics'][p][k] for p in PRODUCERS for k in ['iou','boundary_iou']]
        if not np.isfinite(values).all():raise ValueError('Finite geometry required')
    return min(rows,key=lambda r:(-np.mean([r['metrics'][p][k] for p in PRODUCERS for k in ['iou','boundary_iou']]),
        r['iterations'],BACKBONES.index(r['backbone']),r['strength'],r['gamma']))


def queue(root):
    script=root/'code/scripts/run_samrefiner_campaign.py'
    modes=['preflight_vit_b','preflight_vit_h','grid_vit_b','grid_vit_h','select']+[f'test_{i}' for i in range(1,6)]+['summary','visuals']
    return [dict(name=m,command=[sys.executable,'-u',str(script),m,'--root',str(root)]) for m in modes]


def verify(root):
    proof=read(root/'source_provenance.json')
    for rel,sha in proof['files'].items():
        if digest(root/rel)!=sha:raise ValueError('Frozen SAM campaign changed: '+rel)
    for path,sha in proof.get('dependencies_sha256',{}).items():
        if digest(path)!=sha:raise ValueError('SAM dependency changed: '+path)
    return read(root/'config.json')


def prepare(root,project,reference):
    if (root/'source_provenance.json').exists():verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New destination required')
    verify_seal(reference,reference);ref=read(reference/'config.json')
    roots=ref['producers'];rows=read(reference/'rows.json')
    if len(rows)!=2433 or len({r['patch_id'] for r in rows})!=2433:raise ValueError('Complete inventory required')
    proofs={p:{} for p in PRODUCERS}
    # Reuse the exact input hashes already audited for each held-out fold.
    reference_results=read(reference/'summary.json')['folds']
    for case in reference_results.values():
        original=read(Path(case['root'])/'test_input_provenance.json')['producers']
        for p in PRODUCERS:
            if set(proofs[p])&set(original[p]):raise ValueError('Repeated test input in reference')
            proofs[p].update(original[p])
    for p in PRODUCERS:
        if len(proofs[p])!=2433*6:raise ValueError('Complete cached proofs required')
    for row in rows:
        for kind in ['images','targets']:
            rel=f'inputs/{kind}/{row["patch_id"]}.npy'
            if proofs['hrnet'][rel]!=proofs['unet2d'][rel]:raise ValueError('Shared encoder inputs must match')
    root.mkdir(parents=True,exist_ok=True)
    config=dict(reference=str(reference),producers=roots,seed=42,samples_per_validation=24,
        grid=grid(),backbones=list(BACKBONES),rgb_bands=[2,1,0],rgb_percentiles=[2,98],amp=False,
        checkpoint_policy='Original pretrained SAM, no training; official full-patch SAMRefiner prompts',
        selection='Per split common geometry mean over both producers; validation subset only',
        dependency_paths=['/workspace/pastis-refinement/.samrefiner-deps','/workspace/pastis-refinement/.promptmoe-deps'],
        checkpoints={b:dict(path='/workspace/'+f'sam_{b}_'+('01ec64' if b=='vit_b' else '4b8939')+'.pth',
            sha256=digest('/workspace/'+f'sam_{b}_'+('01ec64' if b=='vit_b' else '4b8939')+'.pth')) for b in BACKBONES},
        indirect_test_fold_dependency=True,independent_outer_test=False)
    save_json(root/'config.json',config);save_json(root/'rows.json',rows);save_json(root/'cache_provenance.json',proofs)
    splits={};sampling={}
    for split in range(1,6):
        folds=fold_spec(split);parts={k:[{key:r[key] for key in ['patch_id','fold','dates']} for r in rows if r['fold'] in allowed] for k,allowed in folds.items()}
        candidates=[];cache=Path(roots['hrnet'])
        for row in parts['val']:
            rel=f'inputs/targets/{row["patch_id"]}.npy'
            if digest(cache/rel)!=proofs['hrnet'][rel]:raise ValueError('Target changed')
            target=np.load(cache/rel,allow_pickle=False);valid=target!=19
            if valid.any():candidates.append((float((target[valid]==1).mean()),row['patch_id']))
        candidates.sort();rng=np.random.default_rng(np.random.SeedSequence([42,split]))
        chosen=[]
        for group in np.array_split(np.arange(len(candidates)),4):chosen += [candidates[int(i)][1] for i in rng.choice(group,6,replace=False)]
        sampling[str(split)]=dict(validation_fold=folds['val'][0],patch_ids=chosen,rule='6 random patches per GT foreground coverage quartile; seed42+split; no test data')
        splits[str(split)]=parts
    save_json(root/'splits.json',splits);save_json(root/'sampling.json',sampling)
    for package in ['parcel_samrefiner','parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','parcel_mixed','scripts','tests','configs']:
        shutil.copytree(project/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    upstream=Path('/workspace/SAMRefiner')
    shutil.copytree(upstream/'segment-anything/segment_anything',root/'code/vendor/segment_anything',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    vendor=root/'code/vendor/SAMRefiner';vendor.mkdir(parents=True)
    for file in ['sam_refiner.py','utils.py']:shutil.copy2(upstream/file,vendor/file)
    templates=root/'code/artifact_templates';templates.mkdir()
    old=reference/'visuals'
    for file in ['panel_style.py','table_style.py']:shutil.copy2(old/file,templates/file)
    save_json(root/'comparison_patches.json',read(old/'provenance.json')['patches'])
    save_json(root/'queue.json',queue(root))
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    files.update({p.name:digest(p) for p in root.glob('*.json')})
    dependency_root=Path('/workspace/pastis-refinement/.samrefiner-deps')
    deps=[str(dependency_root/'FastGeodisCpp.cpython-311-x86_64-linux-gnu.so'),
          str(dependency_root/'FastGeodis/__init__.py'),str(dependency_root/'FastGeodis/_version.py')]
    save_json(root/'source_provenance.json',dict(files=files,created_at=now(),dependencies_sha256={p:digest(p) for p in deps},reference_sha256=digest(reference/'completion.json')))
    verify(root);print('PREPARED',dict(samples_per_validation=24,configurations_per_backbone=18,folds=5),flush=True)


def sample(root,row,producer):
    c=read(root/'config.json');cache=Path(c['producers'][producer]);proof=read(root/'cache_provenance.json')[producer];pid=row['patch_id']
    for rel in [f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'coarse/official_out_of_fold/masks/{pid}.npy',f'coarse/official_out_of_fold/probabilities/{pid}.npy']:
        if digest(cache/rel)!=proof[rel]:raise ValueError('Input changed: '+rel)
    return CascadeDataset(cache,[row],'rgb').native(0)


def rgb(sample):return np.clip(np.rint(sample['image'].numpy().transpose(1,2,0)*255),0,255).astype(np.uint8)


def preflight(root,backbone):
    import torch
    if (root/f'preflight/{backbone}.json').exists():
        proof=read(root/f'preflight/{backbone}.json')
        if proof.get('valid') is not True or proof['source_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Preflight changed')
        return
    c=verify(root);rows=read(root/'splits.json')['1']['val'];model=Backend(root,backbone)
    s=sample(root,rows[0],'hrnet');image=rgb(s)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic();encoded=model.encode(image)
    torch.cuda.synchronize();encode_seconds=time.monotonic()-started
    started=time.monotonic();results=model.refine(encoded,s['coarse_mask'].numpy(),30.,4.,[1,3,5]);torch.cuda.synchronize()
    decode_seconds=(time.monotonic()-started)/5
    from PIL import Image
    from SAMRefiner.sam_refiner import sam_refiner
    temp=root/f'preflight/{backbone}.png';temp.parent.mkdir(exist_ok=True);Image.fromarray(image).save(temp)
    for iterations in [1,3]:
        expected=sam_refiner(str(temp),[s['coarse_mask'].numpy().astype(np.uint8)],model.model,iters=iterations,strength=30,gamma=4)[0][0]>0
        if not np.array_equal(expected,results[iterations]['mask']):raise ValueError('Official SAMRefiner parity failed')
    temp.unlink()
    # Empty prompts must remain valid in the official loop, without identity fallback.
    empty=model.refine(encoded,np.zeros((128,128),bool),30.,4.,[1,3])
    proof=dict(valid=True,backbone=backbone,official_binary_parity_iterations=[1,3],empty_coarse_supported=True,
        encoder_seconds=encode_seconds,decoder_iteration_seconds=decode_seconds,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        probability_native_threshold_verified=True,checkpoint_sha256=c['checkpoints'][backbone]['sha256'],source_sha256=digest(root/'source_provenance.json'))
    save_json(root/f'preflight/{backbone}.json',proof);print('PREFLIGHT',proof,flush=True)


def search(root,backbone):
    verify(root)
    if not read(root/f'preflight/{backbone}.json')['valid']:raise ValueError('GPU preflight required')
    destination=root/'grid'/backbone
    if (destination/'completion.json').exists():verify_seal(destination,root);return
    model=Backend(root,backbone);splits=read(root/'splits.json');sampling=read(root/'sampling.json')
    for split in range(1,6):
        run=destination/f'split_{split}'
        if (run/'completion.json').exists():verify_seal(run,root);continue
        rows=[r for r in splits[str(split)]['val'] if r['patch_id'] in sampling[str(split)]['patch_ids']]
        meters={name(p):{producer:Geometry() for producer in PRODUCERS} for p in grid()}
        started=time.monotonic()
        for index,row in enumerate(rows):
            samples={p:sample(root,row,p) for p in PRODUCERS};encoding=model.encode(rgb(samples['hrnet']))
            for producer,s in samples.items():
                for strength,gamma in itertools.product([8.,30.,60.],[1.,4.]):
                    results=model.refine(encoding,s['coarse_mask'].numpy(),strength,gamma,[1,3,5])
                    for iterations,result in results.items():meters[name(dict(strength=strength,gamma=gamma,iterations=iterations))][producer].update(result['mask'],s['encoded_target'])
            print(f'GRID {backbone} split={split} patch={index+1}/{len(rows)} seconds={time.monotonic()-started:.1f}',flush=True)
        scores=[dict(name=name(p),backbone=backbone,**p,metrics={producer:meters[name(p)][producer].compute() for producer in PRODUCERS}) for p in grid()]
        save_json(run/'scores.json',scores);seal_outputs(run,root,extras=['scores.json'])
    seal_outputs(destination,root,folders=[f'split_{i}' for i in range(1,6)])


def select(root):
    verify(root);selected={}
    for split in range(1,6):
        candidates=[]
        for backbone in BACKBONES:
            run=root/'grid'/backbone/f'split_{split}';verify_seal(run,root);candidates+=read(run/'scores.json')
        selected[str(split)]=pick(candidates)
    save_json(root/'selection.json',dict(splits=selected,selection_source='validation subset only; common across both producers',source_sha256=digest(root/'source_provenance.json')))
    save_json(root/'selection/completion.json',dict(selection_sha256=digest(root/'selection.json'),source_sha256=digest(root/'source_provenance.json')))
    print('SELECTED',selected,flush=True)


def selected(root,split):
    proof=read(root/'selection/completion.json')
    if proof['selection_sha256']!=digest(root/'selection.json') or proof['source_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Selection changed')
    return read(root/'selection.json')['splits'][str(split)]


def evaluate(root,split):
    verify(root);params=selected(root,split);rows=read(root/'splits.json')[str(split)]['test'];model=Backend(root,params['backbone'])
    for index,row in enumerate(rows):
        samples={p:sample(root,row,p) for p in PRODUCERS};encoding=None
        for producer,s in samples.items():
            run=root/f'test/split_{split}/{producer}';record=run/f'evaluation/metadata/{row["patch_id"]}.json'
            paths={kind:run/f'evaluation/{kind}/{row["patch_id"]}.npy' for kind in ['masks','probabilities']}
            if record.exists():
                old=read(record)
                if old['selection_sha256']!=digest(root/'selection.json') or any(digest(paths[k])!=old['files'][k] for k in paths):raise ValueError('Partial test export changed')
                continue
            if encoding is None:encoding=model.encode(rgb(s))
            result=model.refine(encoding,s['coarse_mask'].numpy(),params['strength'],params['gamma'],[params['iterations']])[params['iterations']]
            save_array(paths['masks'],result['mask'].astype(np.uint8));save_array(paths['probabilities'],result['probability'])
            save_json(record,dict(patch_id=row['patch_id'],fold=row['fold'],selection_sha256=digest(root/'selection.json'),
                files={k:digest(v) for k,v in paths.items()},candidate=result['candidate'],predicted_iou=result['predicted_iou']))
        if (index+1)%25==0:print(f'TEST split={split} patch={index+1}/{len(rows)}',flush=True)
    for producer in PRODUCERS:
        run=root/f'test/split_{split}/{producer}'
        if (run/'completion.json').exists():verify_seal(run,root);continue
        meter=PairedMetrics(2);records=[];totals={};aux=[]
        for row in rows:
            s=sample(root,row,producer);pid=row['patch_id'];base=run/'evaluation'
            mask=np.load(base/f'masks/{pid}.npy',allow_pickle=False);p=np.load(base/f'probabilities/{pid}.npy',allow_pickle=False)
            if not np.array_equal(mask,p>=.5):raise ValueError('Mask/probability threshold mismatch')
            coarse=s['coarse_mask'].numpy();target=s['encoded_target'];meter.update(coarse,mask,target,s['coarse_probability'],p)
            patch=PairedMetrics(2);patch.update(coarse,mask,target,s['coarse_probability'],p);m=patch.compute()
            transitions=transition_counts(coarse,mask,target)
            for key,value in transitions.items():
                if key!='harmful_edit_fraction':totals[key]=totals.get(key,0)+value
            valid=target!=19;aux.append(object_ap_ar((mask==1)&valid,(target==1)&valid,s['coarse_probability'])[0])
            records.append(dict(patch_id=pid,**transitions,**{side:m[side] for side in ['coarse','refined']}))
        totals['harmful_edit_fraction']=totals['introduced_errors']/max(totals['changed_valid_pixels'],1)
        metrics=meter.compute();metrics['preservation']=totals
        save_json(run/'evaluation/per_patch.json',records)
        save_json(run/'summary.json',dict(status='completed',model='SAMRefiner',producer=producer,split_id=split,evaluation_fold=rows[0]['fold'],
            patches=len(rows),params=params,metrics=metrics,primary_ap50_own=metrics['refined']['ap'],auxiliary_ap50_producer=float(np.mean(aux)),
            checkpoint_sha256=read(root/'config.json')['checkpoints'][params['backbone']]['sha256'],independent_outer_test=False))
        seal_outputs(run,root,extras=['summary.json'],folders=['evaluation'])


def summarize(root):
    from scripts.run_cascade_cross_validation import aggregate_results
    verify(root);cases={}
    for split in range(1,6):
        tests={}
        for producer in PRODUCERS:
            run=root/f'test/split_{split}/{producer}';verify_seal(run,root);tests[producer]=read(run/'summary.json')
        rows=read(root/'splits.json')[str(split)]['test'];cases[split]=dict(tests=tests,patch_ids=[r['patch_id'] for r in rows])
    aggregate=aggregate_results(cases,read(root/'rows.json'))
    save_json(root/'summary.json',dict(status='completed',model='SAMRefiner',folds=cases,aggregate=aggregate,selection=read(root/'selection.json'),completed_at=now(),independent_outer_test=False))
    lines=['# SAMRefiner: HRNet e U-Net2D','',
        'RGB da mediana temporal; busca em24patches de validação por split;36configurações nos dois backbones. Configuração comum aos dois produtores escolhida por IoU/BoundaryIoU. Teste em todos2433patches, uma vez por produtor.','',
        '| Produtor | Métrica (%) | Antes, média ± DP | Depois, média ± DP | Δ pareado (p.p.) |','|---|---|---:|---:|---:|']
    for producer,metrics in aggregate.items():
        for key in METRICS:
            cells=[f'{100*metrics[side][key]["mean"]:.3f} ± {100*metrics[side][key]["std"]:.3f}' for side in ['coarse','refined','paired_gains']]
            lines.append(f'| {producer} | {key} | '+' | '.join(cells)+' |')
    lines+=['','AP50 própria usa sigmoid dos logits SAM da máscara escolhida. AP50 auxiliar usa confiança do segmentador. Candidatos SAM escolhidos pela IoU prevista pelo próprio SAM; nenhum GT participa da inferência.','',
        'OOF existente reutilizado; permanecem dependências indiretas dos folds de teste. Avaliação não é externamente independente.','',
        '[Painéis e tabelas](visuals/paineis_e_metricas.pdf) · [Melhor/pior/aleatório](visuals/extremos/melhor_pior_aleatorio.pdf)']
    (root/'README.md').write_text('\n'.join(lines)+'\n');seal_outputs(root,root,extras=['summary.json','README.md'])
