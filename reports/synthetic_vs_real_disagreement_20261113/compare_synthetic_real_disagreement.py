"""Paired GT disagreement audit: real OOF, v2 pretraining and strong mixed coarses."""
import csv
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from scipy import ndimage

BASE=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')
CV=BASE/'cascade_cross_validation_80_20_20261112'
OUT=Path('/workspace/pastis-parcel-refinement/reports/synthetic_vs_real_disagreement_20261113')
V2_SOURCE=BASE/'cascade_agnostic_v2_60_20261109/code/parcel_segrefiner/synthetic_v2.py'
spec=importlib.util.spec_from_file_location('frozen_synthetic_v2',V2_SOURCE)
syn=importlib.util.module_from_spec(spec);spec.loader.exec_module(syn)
HASHES={}


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def check(path,expected):
    if sha(path)!=expected:raise ValueError('Input changed: '+str(path))
    HASHES[str(path)]=expected
def measure(mask,target,pid,source,**details):
    valid=target!=19;truth=target==1;mask=np.asarray(mask,dtype=bool)
    if mask.shape!=target.shape:raise ValueError('Unaligned coarse/GT')
    tp=int((mask&truth&valid).sum());fp=int((mask&~truth&valid).sum());fn=int((~mask&truth&valid).sum())
    n=int(valid.sum());gt=int((truth&valid).sum());error=fp+fn
    return dict(source=source,patch_id=pid,valid_pixels=n,gt_positive_pixels=gt,tp=tp,fp=fp,fn=fn,
        errors=error,changed_fraction=error/max(n,1),fp_fraction=fp/max(n,1),fn_fraction=fn/max(n,1),
        iou=tp/max(tp+fp+fn,1),**details)


def replay(task):
    pid,target=task;valid=target!=19;truth=target==1;result=[]
    for epoch in [1,60]:
        for replica in range(4):
            mask,meta=syn.generate_mask(truth,valid,42,epoch,int(pid),replica,'train')
            row=measure(mask,target,pid,'v2_train',epoch=epoch,replica=replica,
                difficulty=meta['requested_band'],in_band=meta['in_band'],fallback=meta.get('fallback'),recipe='+'.join(meta['recipe']))
            if row['fp']!=meta['fp_pixels'] or row['fn']!=meta['fn_pixels']:raise ValueError('Generator severity metadata mismatch')
            result.append(row)
    return result


def summarize(rows):
    n=len(rows);valid=sum(r['valid_pixels'] for r in rows);gt=sum(r['gt_positive_pixels'] for r in rows)
    fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);tp=sum(r['tp'] for r in rows)
    rates=np.array([r['changed_fraction'] for r in rows]);unique=len({r['patch_id'] for r in rows})
    return dict(masks=n,patches=unique,draws_per_patch=n/unique,mean_errors_per_mask=(fp+fn)/n,
        mean_fp_per_mask=fp/n,mean_fn_per_mask=fn/n,mean_valid_pixels_per_mask=valid/n,
        error_fraction=(fp+fn)/valid,fp_fraction=fp/valid,fn_fraction=fn/valid,
        fp_over_gt_foreground=fp/max(gt,1),fn_over_gt_foreground=fn/max(gt,1),
        iou=tp/max(tp+fp+fn,1),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
        error_rate_patch_mean=float(rates.mean()),error_rate_patch_std=float(rates.std(ddof=1)),
        error_rate_patch_quantiles={str(q):float(np.quantile(rates,q)) for q in [0,.1,.25,.5,.75,.9,1]},
        unchanged_fraction=sum(r['errors']==0 for r in rows)/n)


def main():
    started=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    cv=read(CV/'summary.json');cases={int(k):Path(v['root']) for k,v in cv['folds'].items()}
    roots=read(CV/'config.json')['producers'];proofs={p:{} for p in roots}
    for case in cases.values():
        proof=read(case/'test_input_provenance.json')['producers']
        for p in roots:proofs[p].update(proof[p])
    all_rows=read(CV/'rows.json');targets={};results=[]
    for i,row in enumerate(all_rows):
        pid=row['patch_id'];target_rel=f'inputs/targets/{pid}.npy'
        path=Path(roots['hrnet'])/target_rel;check(path,proofs['hrnet'][target_rel]);target=np.load(path,allow_pickle=False)
        if proofs['hrnet'][target_rel]!=proofs['unet2d'][target_rel]:raise ValueError('Producer GT differs')
        targets[pid]=target
        for p in roots:
            rel=f'coarse/official_out_of_fold/masks/{pid}.npy';path=Path(roots[p])/rel;check(path,proofs[p][rel])
            results.append(measure(np.load(path,allow_pickle=False),target,pid,p))
    if len(targets)!=2433:raise ValueError('All2433patchesrequired')
    # Fixed primary validation banks: every geographic fold once, exact stored masks.
    for split,case in cases.items():
        source=Path(read(case/'config.json')['training']['warm_start']).parents[1]
        bank=source/'validation_bank';manifest=read(bank/'manifest.json');source_proof=read(source/'source_provenance.json')
        check(bank/'manifest.json',source_proof['files']['validation_bank/manifest.json'])
        for pid in manifest['patch_ids']:
            path=bank/f'masks/{pid}.npy';check(path,manifest['files'][f'masks/{pid}.npy'])
            metadata=read(bank/f'metadata/{pid}.json');detail=metadata['synthetic_v2']
            results.append(measure(np.load(path,allow_pickle=False),targets[pid],pid,'v2_fixed_validation',difficulty=detail['requested_band']))
    # Actual strong coarses consumed at epoch1 in mixed training. A patch occurs
    # in three training splits; generator is keyed by seed/epoch/pid, so deduplicate.
    strong={}
    for case in cases.values():
        path=case/'training/source_epochs/epoch_01.json'
        completion=read(case/'training/completion.json');check(path,completion['files']['source_epochs/epoch_01.json'])
        for meta in read(path)['synthetic_records']:
            pid=meta['patch_id']
            if pid in strong and strong[pid]!=meta:raise ValueError('Same strong generator key differs across splits')
            strong[pid]=meta
    if set(strong)!=set(targets):raise ValueError('Strong synthetic coverage mismatch')
    for pid,meta in strong.items():
        target=targets[pid];n=int((target!=19).sum());gt=int((target==1).sum());fp=meta['fp_pixels'];fn=meta['fn_pixels'];tp=gt-fn
        results.append(dict(source='strong_mixed_actual',patch_id=pid,valid_pixels=n,gt_positive_pixels=gt,
            tp=tp,fp=fp,fn=fn,errors=fp+fn,changed_fraction=(fp+fn)/max(n,1),fp_fraction=fp/max(n,1),fn_fraction=fn/max(n,1),
            iou=tp/max(tp+fp+fn,1),epoch=1,in_band=meta['in_band'],recipe='+'.join(meta['recipe'])))
    preliminary={s:summarize([r for r in results if r['source']==s]) for s in sorted({r['source'] for r in results})}
    (OUT/'preliminary.json').write_text(json.dumps(preliminary,indent=2)+'\n')
    print('REAL_AND_FIXED_BANKS',json.dumps(preliminary),flush=True)
    print('Replaying seed42 epochs1and60, all4replicas, all2433patches;4CPUworkers',flush=True)
    with mp.get_context('fork').Pool(4) as pool:
        for index,rows in enumerate(pool.imap_unordered(replay,list(targets.items()),chunksize=8)):
            results+=rows
            if (index+1)%250==0:print(f'REPLAY patches={index+1}/2433 seconds={time.monotonic()-started:.1f}',flush=True)
    summaries={s:summarize([r for r in results if r['source']==s]) for s in sorted({r['source'] for r in results})}
    for p in roots:
        expected=sum(case['tests'][p]['metrics']['coarse']['fp']+case['tests'][p]['metrics']['coarse']['fn'] for case in cv['folds'].values())
        actual=sum(r['errors'] for r in results if r['source']==p)
        if expected!=actual:raise ValueError('Real-coarse counts differ from CV reference')
    by_difficulty={d:summarize([r for r in results if r['source']=='v2_train' and r['difficulty']==d]) for d in ['identity','light','medium','strong']}
    by_epoch={str(e):summarize([r for r in results if r['source']=='v2_train' and r['epoch']==e]) for e in [1,60]}
    per_patch={pid:np.mean([r['changed_fraction'] for r in results if r['source']=='v2_train' and r['patch_id']==pid]) for pid in targets}
    real={p:{r['patch_id']:r['changed_fraction'] for r in results if r['source']==p} for p in roots}
    paired={p:dict(fraction_patches_v2_mean_more_errors=float(np.mean([per_patch[pid]>real[p][pid] for pid in targets])),
        mean_error_rate_difference=float(np.mean([per_patch[pid]-real[p][pid] for pid in targets]))) for p in roots}
    v2_rows=[r for r in results if r['source']=='v2_train']
    counts={d:sum(r['difficulty']==d for r in v2_rows) for d in by_difficulty}
    summary=dict(summaries=summaries,v2_by_difficulty=by_difficulty,v2_by_epoch=by_epoch,paired=paired,
        v2_difficulty_counts=counts,v2_in_band_fraction=float(np.mean([r['in_band'] for r in v2_rows])),
        generator_sha256=sha(V2_SOURCE),analysis_script_sha256=sha(__file__),input_sha256=HASHES,
        protocol='2433samepatches,void19excluded;v2trainseed42,epochs1and60,4replicas/patch;fixedbanks=storedprimary;strong=actualmixedepoch1deduplicatedacrosssplits',
        computed_at=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fields=sorted(set().union(*(r.keys() for r in results)))
    with (OUT/'per_mask.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(results)
    names={'hrnet':'HRNet OOF','unet2d':'U-Net2D OOF','v2_train':'Sintética v2 · treino','v2_fixed_validation':'Sintética v2 · validação fixa','strong_mixed_actual':'Sintética forte · ajuste80/20'}
    order=['hrnet','unet2d','v2_train','v2_fixed_validation','strong_mixed_actual']
    lines=['# Diferenças das coarses em relação ao ground truth','',
        'Comparação pareada nos mesmos2433patches; classe1parcela, classes0/2fundo,19ignorado. Erro=FP+FN, dividido pelos pixels válidos. Não confundir com1-IoU, cujo denominador é a união.','',
        'V2 de treino reconstruída exatamente com seed42 nas épocas1e60, quatro réplicas por patch:19464máscaras. Não é auditoria de todas as60épocas. Banco fixo: máscaras primárias salvas dos cinco folds. Forte: corrupções efetivamente consumidas na época1doajuste, deduplicadas porpatch.','',
        '| Coarse | Máscaras | Pixels errados por máscara | Errados/validos (%) | FP/validos (%) | FN/validos (%) | IoU agregada (%) |','|---|---:|---:|---:|---:|---:|---:|']
    for source in order:
        s=summaries[source];lines.append(f'| {names[source]} | {s["masks"]} | {s["mean_errors_per_mask"]:.1f} | {100*s["error_fraction"]:.3f} | {100*s["fp_fraction"]:.3f} | {100*s["fn_fraction"]:.3f} | {100*s["iou"]:.3f} |')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(13,6),facecolor='white');x=np.arange(len(order))
    fp=[100*summaries[s]['fp_fraction'] for s in order];fn=[100*summaries[s]['fn_fraction'] for s in order]
    ax.bar(x,fp,label='Adicionados indevidamente (FP)',color='#f2aa46');ax.bar(x,fn,bottom=fp,label='Removidos da parcela (FN)',color='#e46d96')
    for i,(a,b) in enumerate(zip(fp,fn)):ax.text(i,a+b+.25,f'{a+b:.2f}%'.replace('.',','),ha='center',fontsize=11)
    ax.set_xticks(x,[names[s].replace(' · ','\n') for s in order]);ax.set_ylabel('Pixels diferentes do GT / pixels válidos (%)')
    ax.set_title('Intensidade das coarses: erro em relação ao ground truth',fontsize=16,pad=15,color='#173247');ax.legend(frameon=False,ncol=2,loc='upper left')
    ax.spines[['top','right']].set_visible(False);ax.set_ylim(0,max(np.array(fp)+fn)*1.23);fig.tight_layout();fig.savefig(OUT/'comparacao_erros.png',dpi=180);plt.close(fig)
    print('FINAL_SUMMARY',json.dumps(dict(summaries=summaries,paired=paired,by_difficulty=by_difficulty,by_epoch=by_epoch,seconds=summary['seconds'])),flush=True)


if __name__=='__main__':main()
