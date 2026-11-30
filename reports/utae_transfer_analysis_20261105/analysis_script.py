#!/usr/bin/env python3
"""Post-hoc statistics and mechanism diagnostics; no training or model selection."""
import argparse
from pathlib import Path
import sys
import shutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import ndimage,stats
from parcel_hrnet.engine import digest,save_json
from parcel_hrnet.metrics import object_ap_ar
from scripts.evaluate_segrefiner_utae import read,verify_outputs

NAMES=['utae','segrefiner','erosion1','erosion2']
FIELDS=['tp','fp','fn','boundary_intersection','boundary_union','ap50','ar50','ap50_own','matched','n_pred','n_gt','n_patches']
STRUCTURE=np.ones((3,3),bool)


def metrics(sums):
    a=np.asarray(sums);tp,fp,fn=a[...,0],a[...,1],a[...,2]
    def ratio(x,y):return x/np.maximum(y,1)
    return dict(iou=ratio(tp,tp+fp+fn),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                boundary_iou=ratio(a[...,3],a[...,4]),ap50=ratio(a[...,5],a[...,11]),ar50=ratio(a[...,6],a[...,11]),
                ap50_own=ratio(a[...,7],a[...,11]))


def boundary_band(mask,valid):
    boundary=mask&~ndimage.binary_erosion(mask,structure=STRUCTURE)
    return ndimage.binary_dilation(boundary&valid,structure=STRUCTURE,iterations=2)&valid


def record(mask,truth,valid,probability,own):
    pred=np.asarray(mask,bool)&valid;truth=truth&valid
    ap,ar,npred,ngt=object_ap_ar(pred,truth,probability)
    apown=object_ap_ar(pred,truth,own)[0] if own is not probability else ap
    a,b=boundary_band(pred,valid),boundary_band(truth,valid)
    return np.array([int((pred&truth).sum()),int((pred&~truth&valid).sum()),int((~pred&truth).sum()),
                     int((a&b).sum()),int((a|b).sum()),ap,ar,apown,round(ar*ngt),npred,ngt,1.],float)


def class_component_labels(semantic,valid):
    output=np.zeros(semantic.shape,np.int32);offset=0
    for label in range(1,19):
        components,n=ndimage.label((semantic==label)&valid,structure=STRUCTURE)
        positive=components>0;output[positive]=components[positive]+offset;offset+=n
    return output,offset


def labeled_ap_ar(prediction,truth,probability):
    """Same historical AP formula, preserving explicit predicted region labels."""
    npred,ngt=int(prediction.max()),int(truth.max())
    if not npred or not ngt:return 0.,0.,0
    pa=np.bincount(prediction.ravel(),minlength=npred+1);ga=np.bincount(truth.ravel(),minlength=ngt+1)
    both=(prediction>0)&(truth>0)
    pairs,overlap=np.unique(prediction[both].astype(np.int64)*(ngt+1)+truth[both],return_counts=True)
    ps,gs=pairs//(ngt+1),pairs%(ngt+1)
    good=overlap/(pa[ps]+ga[gs]-overlap)>.5
    matched=np.zeros(npred,bool);matched[ps[good]-1]=True
    scores=np.bincount(prediction.ravel(),weights=probability.ravel(),minlength=npred+1)[1:]/pa[1:]
    order=np.argsort(-scores,kind='stable');tp=np.cumsum(matched[order])
    recall=tp/ngt;precision=tp/np.arange(1,npred+1)
    rr=np.r_[0.,recall,1.];pr=np.r_[0.,precision,0.];pr=np.maximum.accumulate(pr[::-1])[::-1]
    change=np.flatnonzero(rr[1:]!=rr[:-1]);ap=np.sum((rr[change+1]-rr[change])*pr[change+1])
    return float(ap),float(recall[-1]),int(matched.sum())


def center(feature):
    geometry=feature['geometry'];coordinates=geometry['coordinates']
    ring=coordinates[0][0] if geometry['type']=='MultiPolygon' else coordinates[0]
    return np.asarray(ring,float)[:-1].mean(0)


def resampling(features,groups,repetitions,seed=42,class_aware=None):
    """Resample paired clusters; pool counts and weight AP/AR by patch count."""
    unique={key:i for i,key in enumerate(sorted(set(groups)))}
    group_ids=np.array([unique[key] for key in groups]);units=len(unique)
    aggregate=np.stack([np.stack([np.bincount(group_ids,weights=variant[:,j],minlength=units)
                                  for j in range(variant.shape[1])],axis=1) for variant in features])
    if class_aware is not None:
        extra=np.stack([np.bincount(group_ids,weights=class_aware[:,j],minlength=units) for j in range(class_aware.shape[1])],axis=1)
        aggregate=np.concatenate((aggregate,extra[None]),axis=0)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(units,np.full(units,1/units),size=repetitions)
    sampled=[metrics(weights@variant) for variant in aggregate]
    output={}
    for index,name in enumerate(NAMES[1:],1):
        output[name]={}
        for key in sampled[0]:
            delta=sampled[index][key]-sampled[0][key]
            output[name][key]=dict(ci95_pp=(100*np.quantile(delta,[.025,.975])).tolist())
    comparisons={}
    for name,other in [('segrefiner_vs_erosion1',2),('segrefiner_vs_erosion2',3)]+([('segrefiner_vs_class_regions',4)] if class_aware is not None else []):
        comparisons[name]={key:dict(ci95_pp=(100*np.quantile(sampled[1][key]-sampled[other][key],[.025,.975])).tolist()) for key in sampled[0]}
    return dict(units=units,min_patches_per_unit=int(np.bincount(group_ids).min()),
                max_patches_per_unit=int(np.bincount(group_ids).max()),repetitions=repetitions,seed=seed,
                delta_vs_utae=output,direct_comparisons=comparisons)


def run(root,output,repetitions=5000):
    verify_outputs(root)
    c=read(root/'config.json');rows=read(root/'rows.json');original=read(root/'summary.json')
    raw_root=Path('/data/pastis');metadata_path=raw_root/'metadata.geojson';metadata=read(metadata_path)
    if metadata['crs']['properties']['name']!='urn:ogc:def:crs:EPSG::2154':raise ValueError('Expected projected metre coordinates')
    by_id={f['properties']['ID_PATCH']:f for f in metadata['features']}
    output.mkdir(parents=True,exist_ok=True);all_records=[];class_scores=[];details=[];source_hashes={}
    changes={key:0 for key in ('removed','added','removed_correct','removed_harmful','added_correct','added_harmful',
                              'removed_from_margin','removed_from_background','removed_margin_raw_crop','added_on_margin',
                              'coarse_fp_margin','coarse_fp_background','refined_fp_margin','refined_fp_background')}
    topology={key:0 for key in ('class_components','binary_components','multiclass_binary_components','foreground_pixels',
                               'multiclass_foreground_pixels','split_components_any','split_components_min25')}
    raw_counts=np.zeros((len(NAMES),3),np.int64)
    for i,row in enumerate(rows):
        pid=row['patch_id'];data_root=Path(c['coarse_run']);coarse_root=Path(c['coarse_cache'])
        encoded=np.load(data_root/f'inputs/targets/{pid}.npy',allow_pickle=False);valid=encoded!=19;truth=encoded==1
        coarse=np.load(coarse_root/f'coarse/official_out_of_fold/masks/{pid}.npy',allow_pickle=False).astype(bool)
        refined=np.load(root/f'evaluation/masks/{pid}.npy',allow_pickle=False).astype(bool)
        probability=np.load(coarse_root/f'coarse/official_out_of_fold/probabilities/{pid}.npy',allow_pickle=False)[1]
        own=np.load(root/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
        semantic=np.load(root/f'utae_source/masks/{pid}.npy',allow_pickle=False)
        raw_path=raw_root/f'ANNOTATIONS/TARGET_{pid}.npy';raw=np.load(raw_path,allow_pickle=False)[0]
        source_hashes[str(raw_path)]=digest(raw_path)
        if not np.array_equal(valid,raw!=19):raise ValueError('Raw semantic and parcel void differ')
        raw_crop=(raw>=1)&(raw<=18)
        masks=[coarse,refined,ndimage.binary_erosion(coarse,structure=STRUCTURE,iterations=1),
               ndimage.binary_erosion(coarse,structure=STRUCTURE,iterations=2)]
        rec=np.stack([record(mask,truth,valid,probability,own if j==1 else probability) for j,mask in enumerate(masks)])
        all_records.append(rec)
        for j,mask in enumerate(masks):
            raw_counts[j]+=np.array([int((mask&raw_crop&valid).sum()),int((mask&~raw_crop&valid).sum()),int((~mask&raw_crop&valid).sum())])
        removed=coarse&~refined&valid;added=~coarse&refined&valid;margin=encoded==2;bg=encoded==0
        counter=dict(removed=int(removed.sum()),added=int(added.sum()),removed_correct=int((removed&~truth).sum()),
                     removed_harmful=int((removed&truth).sum()),added_correct=int((added&truth).sum()),added_harmful=int((added&~truth).sum()),
                     removed_from_margin=int((removed&margin).sum()),removed_from_background=int((removed&bg).sum()),
                     removed_margin_raw_crop=int((removed&margin&raw_crop).sum()),added_on_margin=int((added&margin).sum()),
                     coarse_fp_margin=int((coarse&margin).sum()),coarse_fp_background=int((coarse&bg).sum()),
                     refined_fp_margin=int((refined&margin).sum()),refined_fp_background=int((refined&bg).sum()))
        for key,value in counter.items():changes[key]+=value
        labels,nclass=class_component_labels(semantic,valid)
        binary,nbinary=ndimage.label(coarse&valid,structure=STRUCTURE);ground,n_gt=ndimage.label(truth&valid,structure=STRUCTURE)
        refined_labels,nref=ndimage.label(refined&valid,structure=STRUCTURE)
        if not np.array_equal(labels>0,(coarse&valid)):raise ValueError('Class-preserving union changed pixels')
        check=labeled_ap_ar(binary,ground,probability)
        if not np.allclose(check[:2],rec[0,[5,6]],rtol=0,atol=1e-12):raise ValueError('Labeled AP implementation differs from historical binary AP')
        class_scores.append(labeled_ap_ar(labels,ground,probability))
        positive=binary>0
        pairs=np.unique(np.stack((binary[positive],semantic[positive]),1),axis=0)
        nclasses=np.bincount(pairs[:,0],minlength=nbinary+1) if len(pairs) else np.zeros(nbinary+1,int)
        multiclass=nclasses>1;multiclass[0]=False
        both=(binary>0)&(refined_labels>0)
        overlap_pairs,overlap_counts=np.unique(np.stack((binary[both],refined_labels[both]),1),axis=0,return_counts=True)
        children=np.bincount(overlap_pairs[:,0],minlength=nbinary+1) if len(overlap_pairs) else np.zeros(nbinary+1,int)
        large_children=np.bincount(overlap_pairs[overlap_counts>=25,0],minlength=nbinary+1) if len(overlap_pairs) else np.zeros(nbinary+1,int)
        local=dict(class_components=nclass,binary_components=nbinary,multiclass_binary_components=int(multiclass.sum()),
                   foreground_pixels=int(positive.sum()),multiclass_foreground_pixels=int(multiclass[binary].sum()),
                   split_components_any=int((children>=2).sum()),split_components_min25=int((large_children>=2).sum()))
        for key,value in local.items():topology[key]+=value
        feature=by_id[pid];xy=center(feature);tile=feature['properties']['TILE']
        details.append(dict(patch_id=pid,tile=tile,center_m=xy.tolist(),topology=local,changes=counter,
                            metrics={name:{k:float(v) for k,v in metrics(rec[j]).items()} for j,name in enumerate(NAMES)}))
        if (i+1)%100==0:print('ANALYZED',i+1,'/',len(rows),flush=True)
    features=np.stack(all_records,axis=1)
    sums=features.sum(axis=1);points={name:{k:float(v) for k,v in metrics(sums[j]).items()} for j,name in enumerate(NAMES)}
    for name,kind in [('utae','coarse'),('segrefiner','refined')]:
        for key in ('iou','precision','recall','boundary_iou'):
            if not np.isclose(points[name][key],original['metrics'][kind][key],rtol=0,atol=1e-12):raise ValueError('Frozen pooled point metric mismatch')
    if not np.isclose(points['segrefiner']['ap50'],original['ap50_utae_scores'],rtol=0,atol=1e-12):raise ValueError('Frozen AP mismatch')
    if not np.isclose(points['segrefiner']['ap50_own'],original['ap50_own_scores'],rtol=0,atol=1e-12):raise ValueError('Frozen own AP mismatch')
    scores=np.array(class_scores);class_features=features[0].copy()
    class_features[:,5]=scores[:,0];class_features[:,6]=scores[:,1];class_features[:,7]=scores[:,0]
    class_features[:,8]=scores[:,2];class_features[:,9]=[d['topology']['class_components'] for d in details]
    uncertainty={'paired_patch':resampling(features,[str(i) for i in range(len(rows))],repetitions,class_aware=class_features)}
    for size in (5000,10000,20000):
        groups=[f'{d["tile"]}/{int(d["center_m"][0]//size)}/{int(d["center_m"][1]//size)}' for d in details]
        uncertainty[f'spatial_{size}m']=resampling(features,groups,repetitions,class_aware=class_features)
    by_tile={}
    for tile in sorted({d['tile'] for d in details}):
        mask=np.array([d['tile']==tile for d in details]);total=features[:,mask].sum(axis=1)
        before,after=metrics(total[0]),metrics(total[1]);by_tile[tile]=dict(patches=int(mask.sum()),
                     delta_pp={k:float(100*(after[k]-before[k])) for k in before})
    changes['fraction_removed_that_were_false_positives']=changes['removed_correct']/max(changes['removed'],1)
    changes['fraction_removed_on_artificial_margins']=changes['removed_from_margin']/max(changes['removed'],1)
    changes['fraction_original_fp_on_artificial_margins']=changes['coarse_fp_margin']/max(changes['coarse_fp_margin']+changes['coarse_fp_background'],1)
    topology['fraction_foreground_in_multiclass_binary_components']=topology['multiclass_foreground_pixels']/max(topology['foreground_pixels'],1)
    class_aware=dict(ap50=float(scores[:,0].mean()),ar50=float(scores[:,1].mean()),
             n_pred=topology['class_components'],matched=int(scores[:,2].sum()),same_binary_pixels=True,
             scope='Diagnostic: semantic-class connected regions are not guaranteed parcel instances')
    raw_metrics={name:dict(iou=float(a[0]/max(a.sum(),1)),precision=float(a[0]/max(a[0]+a[1],1)),
                 recall=float(a[0]/max(a[0]+a[2],1))) for name,a in zip(NAMES,raw_counts)}
    wins={}
    for key in points['utae']:
        delta=np.array([d['metrics']['segrefiner'][key]-d['metrics']['utae'][key] for d in details])
        wins[key]=dict(improved=int((delta>1e-12).sum()),worse=int((delta< -1e-12).sum()),ties=int((np.abs(delta)<=1e-12).sum()),median_delta_pp=float(np.median(delta)*100))
    correlations={}
    ap_delta=np.array([d['metrics']['segrefiner']['ap50']-d['metrics']['utae']['ap50'] for d in details])
    for key in ('class_components','binary_components','multiclass_foreground_pixels'):
        values=np.array([d['topology'][key] for d in details]);rho=stats.spearmanr(values,ap_delta).statistic
        correlations[key]=dict(spearman_rho=float(rho),interpretation='Descriptive association, not causal attribution')
    result=dict(scope='Post-hoc fixed diagnostics on one fold/one trained checkpoint; no tuning or retraining',
                patches=len(rows),point_metrics=points,uncertainty=uncertainty,by_tile=by_tile,wins=wins,
                changes=changes,topology=topology,class_aware_diagnostic=class_aware,
                original_semantic_target_no_artificial_margin=raw_metrics,correlations=correlations,
                bootstrap='Resample paired patches or spatial clusters, pool confusion/boundary counts, patch-weight AP/AR; pointwise95%CIs',
                erosion_controls='Fixed3x3 erosion1/2iterations of input coarse, applied before GTvoid masking; U-TAE confidence unchanged; diagnostic only')
    save_json(output/'summary.json',result);save_json(output/'per_patch.json',details)
    np.savez_compressed(output/'sufficient_statistics.npz',features=features,fields=np.array(FIELDS),models=np.array(NAMES),patch_ids=np.array([r['patch_id'] for r in rows]))
    np.savez_compressed(output/'class_region_statistics.npz',features=class_features,fields=np.array(FIELDS))
    shutil.copyfile(__file__,output/'analysis_script.py')
    source_hashes[str(metadata_path)]=digest(metadata_path)
    for name in ('source_provenance.json','completion.json','summary.json'):source_hashes[str(root/name)]=digest(root/name)
    save_json(output/'provenance.json',dict(evaluation_root=str(root),files=source_hashes,script_sha256=digest(__file__),
              numpy_version=np.__version__,repetitions=repetitions,seed=42))
    verify_outputs(root)
    print('ANALYSIS_COMPLETE',output,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True);p.add_argument('--replicates',type=int,default=5000)
    a=p.parse_args();run(a.evaluation_root,a.output_root,a.replicates)
