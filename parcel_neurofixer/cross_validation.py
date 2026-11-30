"""Sequential, frozen five-split CNN campaign with read-only split1 reuse."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from parcel_hrnet.data import FOLDS
from parcel_hrnet.engine import digest,save_json,datasets_for
from scripts.run_hrnet import exclusive_lock,verify_sources,verify_inputs,now
from .campaign import read,prepare,audit_export,validate_refiner_reference,MODEL,METRICS


def verify_sealed(root):
    root=Path(root);proof=read(root/'completion.json')
    for rel,sha in proof['files'].items():
        if digest(root/rel)!=sha:raise ValueError('Sealed output changed: '+str(root/rel))
    if proof.get('source_sha256') and digest(root/'source_provenance.json')!=proof['source_sha256']:raise ValueError('Sealed source identity changed')
    return proof


def verify_case(root,split):
    root=Path(root);verify_sources(root);verify_sealed(root);c=read(root/'config.json')
    if c['model']!=MODEL or c.get('split_id',1)!=split or c['folds']!=[split]:raise ValueError('Wrong completed producer')
    proof=audit_export(root,c,write=False);result=read(root/'results.json')
    if result['status']!='completed' or result['test_fold']!=FOLDS[split]['test'][0] or result['patches']!=proof['patches']:
        raise ValueError('Completed result/split coverage mismatch')
    if result['producer_checkpoint_sha256']!=proof['checkpoint_sha256']:raise ValueError('Result checkpoint mismatch')
    if c.get('refiner_reference') is not None:
        validate_refiner_reference(c['refiner_reference'],split)
        if result.get('refiner')!=c['refiner_reference']:raise ValueError('Result refiner changed')
        if digest(c['refiner_reference']['checkpoint'])!=c['refiner_reference']['checkpoint_sha256']:raise ValueError('Refiner selected weights changed')
    return result


def aggregate_metrics(cases):
    if set(cases)!=set('12345'):raise ValueError('Exactly five completed splits required')
    if any(cases[str(s)]['test_fold']!=FOLDS[s]['test'][0] for s in range(1,6)):raise ValueError('Wrong/duplicate test folds')
    result={side:{} for side in ['coarse','refined','paired_gains']}
    for key in METRICS:
        before=np.asarray([cases[str(s)]['metrics']['coarse'][key] for s in range(1,6)],dtype=float)
        after=np.asarray([cases[str(s)]['metrics']['refined'][key] for s in range(1,6)],dtype=float)
        if not np.isfinite([before,after]).all() or (before<0).any() or (before>1).any() or (after<0).any() or (after>1).any():raise ValueError('Finite probability-scale metrics required')
        for side,values in [('coarse',before),('refined',after),('paired_gains',after-before)]:
            result[side][key]=dict(mean=float(values.mean()),std=float(values.std(ddof=1)))
    return result


def inventory(root,cases):
    root=Path(root)
    if set(cases)!=set('12345'):raise ValueError('Five producer sources required')
    expected={}
    manifest_sha=digest(root/'inputs/manifest.json')
    for split in range(1,6):
        child=Path(cases[str(split)]);c=read(child/'config.json')
        if c.get('split_id',1)!=split:raise ValueError('Producer source split mismatch')
        if digest(child/'inputs/manifest.json')!=manifest_sha:raise ValueError('Different image/target cache')
        audit_export(child,c,write=False)
        data,_=datasets_for(child,c,split,c.get('max_samples'))
        for row in data['test'].rows:
            pid=row['patch_id']
            if pid in expected:raise ValueError('Repeated OOF patch')
            meta_path=child/f'coarse/official_out_of_fold/metadata/{pid}.json'
            meta=read(meta_path)
            expected[pid]=(child,dict(**{k:v for k,v in meta.items() if k!='source_provenance_sha256'},
                source_provenance_sha256=digest(root/'source_provenance.json'),producer_source_provenance_sha256=meta['source_provenance_sha256'],
                producer_metadata_sha256=digest(meta_path),producer_campaign=str(child.resolve())))
    rows=read(root/'inputs/manifest.json')['rows']
    if set(expected)!={r['patch_id'] for r in rows}:raise ValueError('Incomplete global OOF coverage')
    return expected


def merge_oof(root,cases):
    root=Path(root);base=root/'coarse/official_out_of_fold';expected=inventory(root,cases)
    for pid,(child,meta) in expected.items():
        for kind in ['masks','classes','probabilities']:
            destination=base/kind/f'{pid}.npy';source=child/'coarse/official_out_of_fold'/kind/f'{pid}.npy'
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists() or destination.is_symlink():
                if not destination.is_symlink() or destination.resolve()!=source.resolve():raise ValueError('Existing OOF output changed')
            else:destination.symlink_to(source.resolve())
        out=base/f'metadata/{pid}.json'
        if out.exists():
            if read(out)!=meta:raise ValueError('Existing global metadata changed')
        else:save_json(out,meta)
    return audit_global_oof(root,cases,expected)


def audit_global_oof(root,cases,expected=None):
    root=Path(root);expected=inventory(root,cases) if expected is None else expected;base=root/'coarse/official_out_of_fold'
    for kind,ext in [('masks','npy'),('classes','npy'),('probabilities','npy'),('metadata','json')]:
        if {int(p.stem) for p in (base/kind).glob('*.'+ext)}!=set(expected):raise ValueError('Global coverage mismatch: '+kind)
    for pid,(child,meta) in expected.items():
        if read(base/f'metadata/{pid}.json')!=meta:raise ValueError('Global metadata mismatch')
        for kind in ['masks','classes','probabilities']:
            if digest(base/kind/f'{pid}.npy')!=meta['artifacts_sha256'][kind]:raise ValueError('Global array checksum mismatch')
    proof=dict(valid=True,model=MODEL,patches=len(expected),producers=[1,2,3,4,5],test_folds=[1,2,3,4,5],
        source_provenance_sha256=digest(root/'source_provenance.json'),completed_at=now())
    save_json(root/'coarse/provenance_audit.json',proof);return proof


def verify_parent(root):
    verify_sources(root);verify_inputs(root);proof=read(root/'source_provenance.json');c=read(root/'config.json')
    if digest(root/'selection.json')!=proof['selection_sha256']:raise ValueError('Diagnostic selection changed')
    for path,sha in proof['external_files'].items():
        if digest(path)!=sha:raise ValueError('External reference changed: '+path)
    return c


def prepare_cv(root,project,reference,refiner_cv):
    root,project,reference,refiner_cv=map(Path,(root,project,reference,refiner_cv))
    if (root/'prepared.json').exists():verify_parent(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New CV directory required')
    original=verify_case(reference,1);old=read(reference/'config.json')
    exact=dict(model=MODEL,latent_dim=128,epochs=100,batch_size=4,eval_batch_size=4,learning_rate=.001,
        seed=1,precision='bf16',temporal_mode='median',device='cuda',max_samples=None)
    if any(old.get(k)!=v for k,v in exact.items()):raise ValueError('Reference must be the original full CNN baseline')
    source=read(refiner_cv/'summary.json')
    if set(source['folds'])!=set('12345'):raise ValueError('Five completed Cascade CV splits required')
    cases={str(s):str(reference if s==1 else root/f'splits/split_{s}') for s in range(1,6)}
    refiner_roots={key:row['root'] for key,row in source['folds'].items()}
    if digest(Path(refiner_roots['1'])/'training/best_model.pth')!=original['refiner']['checkpoint_sha256']:raise ValueError('Split1 Cascade differs from the reused experiment')
    c={k:v for k,v in old.items() if k not in ['refiner_reference','split_id']}
    c.update(folds=[1,2,3,4,5],cases=cases,reused_split=1,reference=str(reference),refiner_cv=str(refiner_cv),refiner_roots=refiner_roots,
        summary_averaging='Unweighted5fold mean;sampleSDddof1;paired fold differences',indirect_test_fold_dependency=True,independent_outer_test=False)
    root.mkdir(parents=True,exist_ok=True)
    for name in ['parcel_neurofixer','neurofixer','parcel_unet2d','parcel_hrnet','parcel_cascade','parcel_segrefiner','parcel_mixed','parcel_samrefiner','scripts','tests','configs']:
        shutil.copytree(project/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    target=root/'code/reports/bce_edge_panel_fold5_20261111';target.mkdir(parents=True)
    for name in ['generate_panel.py','generate_metrics.py']:shutil.copy2(project/'reports/bce_edge_panel_fold5_20261111'/name,target/name)
    templates=root/'code/artifact_templates';templates.mkdir()
    shutil.copy2(refiner_cv/'visuals/panel_style.py',templates/'panel_style.py')
    (root/'inputs').symlink_to(reference/'inputs');save_json(root/'config.json',c)
    save_json(root/'input_provenance.json',dict(manifest_sha256=digest(root/'inputs/manifest.json'),source_cache=old['source_cache'],producer_predictions_used=False))
    rows=read(root/'inputs/manifest.json')['rows'];by_id={r['patch_id']:r for r in rows}
    selected=read(refiner_cv/'visuals/provenance.json')
    patches=[]
    for row in selected['patches']:
        if by_id[row['id']]['fold']!=row['fold']:raise ValueError('Invalid historical diagnostic selection')
        patches.append({k:row[k] for k in ['id','fold','split','coverage']})
    if len(patches)!=5 or {r['fold'] for r in patches}!=set(range(1,6)):raise ValueError('One diagnostic example per fold required')
    save_json(root/'selection.json',dict(seed=selected['selection']['seed'],rule=selected['selection']['rule'],patches=patches,
        random_patch_id=patches[0]['id'],extremes='Posthoc max/min per-patch deltaIoU; random patch fixed by GT-only sampling before training'))
    external={str(reference/rel):digest(reference/rel) for rel in ['config.json','source_provenance.json','completion.json','training/fold_1/best_checkpoint.pt','training/fold_1/summary.json']}
    for rel in ['summary.json','config.json','visuals/provenance.json']:external[str(refiner_cv/rel)]=digest(refiner_cv/rel)
    save_json(root/'source_provenance.json',dict(created_at=now(),config_sha256=digest(root/'config.json'),selection_sha256=digest(root/'selection.json'),external_files=external,
        files={str(p.relative_to(root/'code')):digest(p) for p in (root/'code').rglob('*') if p.is_file()}))
    verify_parent(root)
    baseline=reference.parent/'unet2d_median_oof_20261108'
    for split in range(2,6):prepare(Path(cases[str(split)]),root/'code',baseline,split_id=split,refiner_root=refiner_roots[str(split)])
    (root/'training').mkdir();(root/'test').mkdir()
    for split,path in cases.items():
        (root/f'training/fold_{split}').symlink_to(Path(path)/f'training/fold_{split}')
        (root/f'test/fold_{split}').symlink_to(Path(path)/f'test/fold_{split}')
    history=read(reference/'training/fold_1/history.json')
    elapsed=sum(sum(r[k]['seconds'] for k in ['optimization','train','val']) for r in history)
    save_json(root/'prepared.json',dict(model=MODEL,reused_split=1,new_splits=[2,3,4,5],epochs_per_new_producer=100,
        reference_training_seconds=elapsed,estimated_remaining_seconds=elapsed*4,folds=FOLDS,created_at=now()))


def summarize(root):
    c=read(root/'config.json');cases={s:verify_case(Path(path),int(s)) for s,path in c['cases'].items()}
    merge_oof(root,c['cases']);aggregate=aggregate_metrics(cases)
    aux=np.array([r['auxiliary_refined_ap_producer_confidence'] for r in cases.values()])
    totals={}
    for result in cases.values():
        for key,value in result['metrics']['preservation'].items():
            if key!='harmful_edit_fraction':totals[key]=totals.get(key,0)+value
    totals['harmful_edit_fraction']=totals['introduced_errors']/totals['changed_valid_pixels'] if totals['changed_valid_pixels'] else None
    result=dict(status='completed',model=MODEL,patches=sum(r['patches'] for r in cases.values()),folds={s:dict(root=c['cases'][s],result=r) for s,r in cases.items()},
        aggregate=aggregate,auxiliary_refined_ap_producer_confidence=dict(mean=float(aux.mean()),std=float(aux.std(ddof=1))),preservation=totals,
        independent_outer_test=False,indirect_test_fold_dependency=True,averaging=c['summary_averaging'],completed_at=now())
    save_json(root/'summary.json',result)
    with (root/'metrics_per_fold.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['split','test_fold','stage',*METRICS]);writer.writeheader()
        for s,r in cases.items():
            for side in ['coarse','refined']:writer.writerow(dict(split=s,test_fold=r['test_fold'],stage=side,**{k:r['metrics'][side][k] for k in METRICS}))
    with (root/'metrics_mean_std.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['metric','stage','mean','sample_std']);writer.writeheader()
        for side in aggregate:
            for key,value in aggregate[side].items():writer.writerow(dict(metric=key,stage=side,mean=value['mean'],sample_std=value['std']))
    text='# NeuroFuser CNN — validação cruzada\n\nCinco splits oficiais; split1 reutilizado;100 épocas em cada produtor; melhor IoU de validação.\n\n'
    text+='| Métrica | Antes (%) | Depois (%) | Δ (p.p.) |\n|---|---:|---:|---:|\n'
    for key in METRICS:
        text+='| '+key+' | '+' | '.join(f'{100*aggregate[side][key]["mean"]:.3f} ± {100*aggregate[side][key]["std"]:.3f}' for side in ['coarse','refined','paired_gains'])+' |\n'
    text+='\nMédia não ponderada e DP amostral entre5folds; diferenças pareadas calculadas antes do arredondamento. AP50 usa a confiança de cada modelo. Cascade correspondente ao split, com dependência indireta OOF previamente aceita.\n'
    (root/'README.md').write_text(text);return result


def running_child(pid,root):
    try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
    except OSError:return False
    return any(a.endswith(b'/run_neurofuser_cnn.py') for a in args) and str(root).encode() in args


def run_cv(root):
    root=Path(root)
    with exclusive_lock(root/'controller.lock'),exclusive_lock(root/'gpu_execution.lock'):
        c=verify_parent(root)
        if (root/'completion.json').exists():verify_sealed(root);return
        (root/'logs').mkdir(exist_ok=True)
        for split in range(1,6):
            child=Path(c['cases'][str(split)])
            if (child/'completion.json').exists():verify_case(child,split);continue
            if split==1:raise ValueError('Reused completed split1 is required')
            previous=read(root/'status.json') if (root/'status.json').exists() else {}
            if previous.get('split')==split and previous.get('child_pid'):
                while running_child(previous['child_pid'],child):time.sleep(30)
                if (child/'completion.json').exists():verify_case(child,split);continue
            command=[sys.executable,'-u',str(child/'code/scripts/run_neurofuser_cnn.py'),'run','--root',str(child)]
            with (root/f'logs/split_{split}.log').open('a') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                save_json(root/'status.json',dict(phase='training_and_refinement',split=split,test_fold=FOLDS[split]['test'][0],child_pid=process.pid,updated_at=now()))
                print('START',split,'test',FOLDS[split]['test'][0],'pid',process.pid,flush=True)
                status=process.wait()
            if status:raise RuntimeError(f'CNN split{split} exited{status}; see logs/split_{split}.log')
            verify_case(child,split);print('COMPLETE SPLIT',split,flush=True)
        save_json(root/'status.json',dict(phase='aggregation',updated_at=now()));summarize(root)
        save_json(root/'status.json',dict(phase='visuals',updated_at=now()))
        from .cv_visuals import generate
        generate(root)
        files={name:digest(root/name) for name in ['summary.json','metrics_per_fold.csv','metrics_mean_std.csv','README.md','coarse/provenance_audit.json']}
        for folder in ['visuals','coarse/official_out_of_fold']:
            files.update({str(p.relative_to(root)):digest(p) for p in (root/folder).rglob('*') if p.is_file()})
        save_json(root/'completion.json',dict(status='completed',files=files,source_sha256=digest(root/'source_provenance.json'),completed_at=now()))
        save_json(root/'status.json',dict(phase='completed',updated_at=now()))
