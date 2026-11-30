#!/usr/bin/env python3
"""Audit v2 difficulty from training GT only; never load producer predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from parcel_segrefiner.synthetic_v2 import generate_mask,policy


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def audit(manifest,targets,output,epochs=(1,),seed=42,plots=True):
    manifest=Path(manifest);targets=Path(targets);output=Path(output)
    rows=json.loads(manifest.read_text())['train']
    if not rows or any(r['fold'] not in (1,2,3) for r in rows):raise ValueError('Audit requires training folds1–3 only')
    if len({r['patch_id'] for r in rows})!=len(rows):raise ValueError('Duplicate training patch IDs')
    if not epochs or any(type(e) is not int or e<1 for e in epochs) or len(set(epochs))!=len(epochs):raise ValueError('Distinct positive audit epochs required')
    if type(seed) is not int or seed<0:raise ValueError('Nonnegative integer seed required')
    if output.exists() and any(output.iterdir()):raise ValueError('Audit output must be empty; preserve previous reports')
    records=[];hashes={};cached={}
    for index,row in enumerate(rows):
        pid=int(row['patch_id']);path=targets/f'{pid}.npy';encoded=np.load(path,allow_pickle=False)
        if encoded.ndim!=2 or not np.isin(encoded,[0,1,2,19]).all():raise ValueError('Invalid encoded training target')
        target=encoded==1;valid=encoded!=19;hashes[path.name]=digest(path);cached[pid]=(target,valid)
        for epoch in epochs:
            for replica in range(4):
                mask,meta=generate_mask(target,valid,seed,epoch,pid,replica)
                tp=int((mask&target&valid).sum());fp=int((mask&~target&valid).sum());fn=int((~mask&target&valid).sum())
                measured=tp/(tp+fp+fn) if tp+fp+fn else 1.
                if not np.isclose(meta['iou'],measured) or mask[~valid].any():raise AssertionError('Corruption diagnostics disagree with mask')
                records.append(dict(patch_id=pid,fold=row['fold'],epoch=epoch,replica=replica,
                    requested_band=meta['requested_band'],in_band=meta['in_band'],iou=meta['iou'],
                    changed_fraction=meta['changed_fraction'],fp_pixels=meta['fp_pixels'],fn_pixels=meta['fn_pixels'],
                    attempts=meta['attempts'],recipe='+'.join(meta['recipe']) or 'identity',
                    requested_recipe='+'.join(meta.get('requested_recipe',[])) or 'identity',fallback=meta['fallback']))
        if index%200==0:print(f'Audited {index}/{len(rows)} training patches',flush=True)
    summary=dict(generator_policy=policy(),manifest_sha256=digest(manifest),target_sha256=hashes,
        source_sha256=digest(ROOT/'parcel_segrefiner/synthetic_v2.py'),audit_script_sha256=digest(__file__),
        training_patches=len(rows),epochs=list(epochs),seed=seed,samples=len(records),
        producer_predictions_accessed=False,test_arrays_accessed=False,measurement='native_valid_pixels_before_crop_and_q_sample',
        in_band_count=sum(r['in_band'] for r in records),fallback_count=sum(not r['in_band'] for r in records),
        mean_iou=float(np.mean([r['iou'] for r in records])),median_iou=float(np.median([r['iou'] for r in records])),
        iou_ge_095_pct=float(100*np.mean([r['iou']>=.95 for r in records])),
        mean_changed_pct=float(100*np.mean([r['changed_fraction'] for r in records])),
        mean_attempts=float(np.mean([r['attempts'] for r in records])))
    summary['bands']={}
    for band in ('identity','light','medium','strong'):
        rs=[r for r in records if r['requested_band']==band]
        summary['bands'][band]=dict(n=len(rs),in_band=sum(r['in_band'] for r in rs),
            mean_iou=float(np.mean([r['iou'] for r in rs])) if rs else None,
            mean_changed_pct=float(100*np.mean([r['changed_fraction'] for r in rs])) if rs else None)
    summary['recipes']={recipe:sum(r['recipe']==recipe for r in records) for recipe in sorted({r['recipe'] for r in records})}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'samples.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if plots:_plot(cached,records,epochs[0],seed,output)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('target_sha256','generator_policy')},indent=2),flush=True)
    return summary


def _plot(cached,records,epoch,seed,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=sorted(cached,key=lambda pid:(cached[pid][0].sum(),pid))
    selected=[ids[int(q*(len(ids)-1))] for q in (0,.25,.5,.75,1)]
    fig,axes=plt.subplots(5,5,figsize=(13,13),squeeze=False)
    for ri,pid in enumerate(selected):
        target,valid=cached[pid];items=[(target,'GT')]
        for replica in range(4):
            mask,meta=generate_mask(target,valid,seed,epoch,pid,replica)
            label=f"{meta['requested_band']} | IoU {meta['iou']:.2f}"+(' *' if not meta['in_band'] else '')
            items.append((mask,label+'\n'+('+'.join(meta['recipe']) or 'identity')))
        for ci,(mask,title) in enumerate(items):
            rgb=np.zeros((*target.shape,3),np.float32);rgb[target&mask]=.75
            rgb[mask&~target]=(1,.2,.1);rgb[target&~mask]=(.15,.5,1)
            axes[ri,ci].imshow(rgb);axes[ri,ci].axis('off');axes[ri,ci].set_title(title,fontsize=8)
            if ci==0:axes[ri,ci].text(-.03,.5,f'patch {pid}',transform=axes[ri,ci].transAxes,ha='right',fontsize=8)
    fig.suptitle('Sintetico v2: quatro replicas estratificadas por dificuldade\nCinza: acerto positivo | vermelho: FP | azul: FN | * fora da faixa solicitada',fontsize=12)
    fig.tight_layout(rect=[.035,0,1,.95]);fig.savefig(output/'examples.png',dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for band,color in [('identity','gray'),('light','green'),('medium','orange'),('strong','red')]:
        values=[r['iou'] for r in records if r['requested_band']==band]
        ax.hist(values,bins=np.linspace(0,1,31),alpha=.5,label=band,color=color)
    ax.set(xlabel='IoU com GT, antes do recorte e da difusao',ylabel='Mascaras',title='Dificuldade solicitada e distribuicao atingida');ax.legend()
    fig.tight_layout();fig.savefig(output/'difficulty.png',dpi=145);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--targets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--epochs',type=int,nargs='+',default=[1])
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--no-plot',action='store_true')
    args=parser.parse_args();audit(args.manifest,args.targets,args.output,args.epochs,args.seed,not args.no_plot)
