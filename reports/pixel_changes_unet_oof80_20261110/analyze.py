"""Independent pixel-transition counts from sealed original fold5 predictions."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')
MIXED=ROOT/'unet_oof80_strong20_refiners_20261109'
OUT=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
PROVENANCE={}


def load(path,expected):
    path=Path(path);got=sha(path)
    if got!=expected:raise ValueError('Input hash changed: '+str(path))
    PROVENANCE[str(path)]=got
    return np.load(path,allow_pickle=False)


def counts(coarse,refined,target):
    valid=target!=19;truth=target==1;changed=(coarse!=refined)&valid
    fixed=changed&(refined==truth);broken=changed&(refined!=truth)
    before=(coarse!=truth)&valid;after=(refined!=truth)&valid
    result=dict(total_pixels=target.size,valid_pixels=int(valid.sum()),changed_valid_pixels=int(changed.sum()),
        changed_ignored_pixels=int(((coarse!=refined)&~valid).sum()),
        fixed_errors=int(fixed.sum()),introduced_errors=int(broken.sum()),
        net_errors_removed=int(before.sum()-after.sum()),original_errors=int(before.sum()),remaining_errors=int(after.sum()),
        original_errors_unchanged=int((before&~changed).sum()),
        removed_fp=int((coarse&~refined&~truth&valid).sum()),removed_tp=int((coarse&~refined&truth&valid).sum()),
        added_tp=int((~coarse&refined&truth&valid).sum()),added_fp=int((~coarse&refined&~truth&valid).sum()),
        tp=int((refined&truth&valid).sum()),fp=int((refined&~truth&valid).sum()),fn=int((~refined&truth&valid).sum()))
    assert result['changed_valid_pixels']==result['fixed_errors']+result['introduced_errors']
    assert result['net_errors_removed']==result['fixed_errors']-result['introduced_errors']
    assert result['remaining_errors']==result['fp']+result['fn']
    return result


def main():
    rows=read(MIXED/'split_manifest.json')['test'];assert len(rows)==496 and all(r['fold']==5 for r in rows)
    settings=read(MIXED/'config.json');cache=Path(settings['coarse_run'])
    inputs=read(MIXED/'test_input_provenance.json')['files']
    endpoints={
        'cascade_synthetic':(ROOT/'cascade_agnostic_v2_60_20261109/test/unet2d','evaluation'),
        'cascade_mixed':(MIXED/'test/cascade','evaluation'),
        'segrefiner_synthetic':(ROOT/'segrefiner_v2_unet2d_fold5_20261108','evaluation'),
        'segrefiner_mixed':(MIXED/'test/segrefiner','evaluation'),
    }
    seals={key:read(run/'completion.json')['files'] for key,(run,_) in endpoints.items()}
    records={key:[] for key in endpoints};aggregate={};changes_between={key:[] for key in ['cascade','segrefiner']}
    roi=dict(valid_outside_crop=0,fn_outside_crop=0,original_fn=0,empty_coarse_patches=0,patches=496)
    for row in rows:
        pid=row['patch_id'];rel=f'inputs/targets/{pid}.npy'
        target=load(cache/rel,inputs[rel]);rel=f'coarse/official_out_of_fold/masks/{pid}.npy'
        original=load(cache/rel,inputs[rel]);assert np.isin(original,[0,1]).all();coarse=original.astype(bool)
        masks={};valid=target!=19;truth=target==1
        inside=np.zeros(coarse.shape,bool)
        if coarse.any():
            y,x=np.where(coarse);pad=settings['models']['segrefiner']['pad_width']
            inside[max(0,y.min()-pad):min(coarse.shape[0],y.max()+1+pad),max(0,x.min()-pad):min(coarse.shape[1],x.max()+1+pad)]=True
        else:roi['empty_coarse_patches']+=1
        roi['valid_outside_crop']+=int((valid&~inside).sum())
        roi['fn_outside_crop']+=int((truth&~coarse&valid&~inside).sum());roi['original_fn']+=int((truth&~coarse&valid).sum())
        for key,(run,folder) in endpoints.items():
            rel=f'{folder}/masks/{pid}.npy';pred=load(run/rel,seals[key][rel]);assert np.isin(pred,[0,1]).all()
            mask=pred.astype(bool);assert mask.shape==target.shape;masks[key]=mask
            c=counts(coarse,mask,target);c.update(patch_id=pid,changed_valid_pct=100*c['changed_valid_pixels']/max(c['valid_pixels'],1))
            records[key].append(c)
        for key in changes_between:
            a,b=masks[key+'_synthetic'],masks[key+'_mixed']
            changes_between[key].append(dict(patch_id=pid,changed_valid_pixels=int(((a!=b)&valid).sum()),valid_pixels=int(valid.sum())))
    for key,per_patch in records.items():
        total={k:sum(r[k] for r in per_patch) for k in per_patch[0] if k not in ['patch_id','changed_valid_pct']}
        rates=np.asarray([r['changed_valid_pct'] for r in per_patch]);changes=np.asarray([r['changed_valid_pixels'] for r in per_patch])
        total.update(changed_valid_pct=100*total['changed_valid_pixels']/total['valid_pixels'],
            mean_changed_pixels_per_patch=float(changes.mean()),median_changed_pixels_per_patch=float(np.median(changes)),
            median_patch_changed_pct=float(np.median(rates)),p10_patch_changed_pct=float(np.percentile(rates,10)),p90_patch_changed_pct=float(np.percentile(rates,90)),
            unchanged_patches=int((changes==0).sum()),patches_changed=int((changes>0).sum()),
            fixed_share_of_changes_pct=100*total['fixed_errors']/max(total['changed_valid_pixels'],1),
            original_error_recovery_pct=100*total['fixed_errors']/total['original_errors'],
            net_original_error_reduction_pct=100*total['net_errors_removed']/total['original_errors'],
            unchanged_original_error_pct=100*total['original_errors_unchanged']/total['original_errors'])
        if key.endswith('_mixed'):
            name=key.split('_')[0];saved=read(MIXED/f'test/{name}/summary.json')['metrics']
        else:
            run,_=endpoints[key];saved=read(run/'summary.json')['metrics']
        for metric in ['tp','fp','fn','valid_pixels']:assert total[metric]==saved['refined'][metric],(key,metric)
        assert total['changed_valid_pixels']==saved['confidence_diagnostics']['changed_valid_pixels']
        aggregate[key]=total
        with (OUT/f'{key}_per_patch.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(per_patch[0]));writer.writeheader();writer.writerows(per_patch)
    difference={key:dict(changed_valid_pixels=sum(r['changed_valid_pixels'] for r in per_patch),
                        changed_patches=sum(r['changed_valid_pixels']>0 for r in per_patch)) for key,per_patch in changes_between.items()}
    result=dict(created_at=datetime.now(timezone.utc).isoformat(),patches=496,geographic_fold=5,
        definition='Binary parcel/background masks; target19 ignored; target2 treated as background; direct XOR against original U-Net2D OOF mask',
        endpoints=aggregate,mixed_vs_synthetic_masks=difference,segrefiner_crop_coverage=roi,
        training={key:dict(summary=read(MIXED/f'training/{key}/summary.json'),history=read(MIXED/f'training/{key}/history.json')) for key in ['cascade','segrefiner']},
        independent_outer_test=False,indirect_test_fold_dependency=True)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'input_provenance.json').write_text(json.dumps(dict(files=PROVENANCE,script_sha256=sha(Path(__file__))),indent=2)+'\n')
    print(json.dumps(dict(endpoints=aggregate,mixed_vs_synthetic=difference,crop=roi),indent=2))


if __name__=='__main__':main()
