"""Versioned, producer-free coarse masks with stratified geometric difficulty.

Only binary ground truth and validity enter this module. Severity priors are
specified in code, not fitted to a producer. Native-resolution acceptance is
reported explicitly; crop/resize and the diffusion transition happen downstream.
"""
from copy import deepcopy

import numpy as np
from scipy import ndimage

VERSION = 'model_agnostic_v2'
_VERSION_SEED = 20061106
_BANDS = {'light': (.85, .95), 'medium': (.65, .85), 'strong': (.35, .65)}
_EMPTY_BANDS = {'light': (.01, .05), 'medium': (.05, .15), 'strong': (.15, .30)}
_TRAIN_RECIPES = (
    ('boundary',), ('shift',), ('holes',), ('blobs',), ('resample',),
    ('component_drop',), ('region_add',), ('split',), ('merge',),
    ('boundary', 'holes'), ('shift', 'region_add'), ('boundary', 'component_drop'),
    ('resample', 'blobs'), ('split', 'region_add'), ('merge', 'holes'),
    ('component_drop', 'blobs'), ('boundary', 'region_add'),
)
_STRESS_RECIPES = (
    ('boundary', 'component_drop', 'region_add'),
    ('shift', 'holes', 'merge'), ('split', 'region_add', 'boundary'),
    ('resample', 'component_drop', 'blobs'),
)


def policy():
    """Return a fresh JSON-serializable copy of the fixed, versioned priors."""
    return deepcopy(dict(version=VERSION, replicas=4, max_attempts=16,
        proportions=dict(identity=.05, light=.20, medium=.50, strong=.25),
        iou_bands={k:list(v) for k,v in _BANDS.items()},
        empty_fp_bands={k:list(v) for k,v in _EMPTY_BANDS.items()},
        recipes=dict(train=[list(r) for r in _TRAIN_RECIPES], stress=[list(r) for r in _STRESS_RECIPES]),
        calibration='fixed_geometric_priors_no_producer_predictions',
        acceptance_resolution='native_valid_pixels', stress_used_for_selection=False))


def _binary(value, name):
    value=np.asarray(value)
    if value.ndim!=2 or 0 in value.shape or not np.isin(value,[0,1]).all():
        raise ValueError(f'{name} must be a nonempty binary 2D array')
    return value.astype(bool,copy=False)


def _regions(mask):
    labels,count=ndimage.label(mask)
    areas=np.bincount(labels.ravel(),minlength=count+1)[1:]
    return labels,areas


def _scale(mask):
    _,areas=_regions(mask)
    return max(1.,float(np.median(np.sqrt(areas))) if len(areas) else min(mask.shape)/5.)


def _disk(mask, y, x, radius, value):
    radius=max(1.,float(radius));r=int(np.ceil(radius));h,w=mask.shape
    y0,y1=max(0,y-r),min(h,y+r+1);x0,x1=max(0,x-r),min(w,x+r+1)
    yy,xx=np.ogrid[y0:y1,x0:x1]
    view=mask[y0:y1,x0:x1];view[(yy-y)**2+(xx-x)**2<=radius**2]=value


def _band_line(shape, a, b, width):
    yy,xx=np.indices(shape);a=np.asarray(a,float);b=np.asarray(b,float)
    dy,dx=b-a;denom=dy*dy+dx*dx
    u=np.clip(((yy-a[0])*dy+(xx-a[1])*dx)/max(denom,1),0,1)
    return (yy-a[0]-u*dy)**2+(xx-a[1]-u*dx)**2<=max(.6,width)**2


def apply_operation(mask, target, valid, rng, name, strength):
    """Apply a geometric operator; labels are connected regions, not parcel IDs."""
    mask=np.asarray(mask,bool)&valid;target=np.asarray(target,bool)&valid
    result=mask.copy();scale=_scale(target);strength=float(np.clip(strength,0,1))
    if name=='boundary':
        sigma=max(1.,scale*rng.uniform(.12,.35))
        field=ndimage.gaussian_filter(rng.standard_normal(mask.shape),sigma=sigma)
        field/=max(float(field.std()),1e-8)
        distance=ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
        amplitude=scale*(.015+.30*strength)
        bias=rng.uniform(-.6,.6)*amplitude
        result=distance+field*amplitude+bias>=0
    elif name=='shift':
        amount=max(1,int(np.ceil(scale*(.01+.35*strength))))
        angle=rng.uniform(0,2*np.pi)
        delta=np.rint([np.sin(angle)*amount,np.cos(angle)*amount]).astype(int)
        result=ndimage.shift(mask.astype(np.uint8),delta,order=0,mode='constant',cval=0).astype(bool)
    elif name in ('holes','blobs'):
        eligible=(result if name=='holes' else ~result)&valid
        if name=='blobs' and mask.any():
            eligible &= ndimage.distance_transform_edt(~mask)<=scale*(.3+strength)
        locations=np.argwhere(eligible)
        if len(locations):
            radius=max(1.,scale*(.04+.22*strength))
            budget=max(int(target.sum()),int(valid.sum()*.05))*(.02+.55*strength)
            count=min(64,max(1,int(np.ceil(budget/(np.pi*radius*radius)))))
            for _ in range(count):
                y,x=locations[int(rng.integers(len(locations)))]
                _disk(result,int(y),int(x),radius*rng.uniform(.6,1.4),name=='blobs')
    elif name=='component_drop':
        labels,areas=_regions(mask);budget=max(1,int(mask.sum()*(.05+.65*strength)));removed=0
        for index in rng.permutation(len(areas)):
            area=int(areas[index])
            if area>=mask.sum() or (removed and removed+area>budget):continue
            result[labels==index+1]=False;removed+=area
            if removed>=budget:break
    elif name=='region_add':
        labels,areas=_regions(target)
        if len(areas):
            region=labels==int(rng.integers(1,len(areas)+1));ys,xs=np.where(region)
            region=region[ys.min():ys.max()+1,xs.min():xs.max()+1]
            region=np.rot90(region,int(rng.integers(4)))
            factor=rng.uniform(.4,1.)*(.5+strength)
            region=ndimage.zoom(region.astype(np.uint8),factor,order=0).astype(bool)
            if region.size:
                locations=np.argwhere(valid&~mask)
                if len(locations):
                    y,x=locations[int(rng.integers(len(locations)))];h,w=mask.shape
                    rh,rw=region.shape;y0=max(0,min(int(y)-rh//2,h-1));x0=max(0,min(int(x)-rw//2,w-1))
                    rh,rw=min(rh,h-y0),min(rw,w-x0)
                    result[y0:y0+rh,x0:x0+rw]|=region[:rh,:rw]
        else:
            locations=np.argwhere(valid)
            if len(locations):
                y,x=locations[int(rng.integers(len(locations)))];_disk(result,int(y),int(x),scale*(.3+strength),True)
    elif name=='split':
        labels,areas=_regions(mask)
        if len(areas):
            ids=rng.permutation(len(areas))[:max(1,int(np.ceil(len(areas)*(.1+.7*strength))))]
            for index in ids:
                ys,xs=np.where(labels==index+1)
                # Cut through an actual foreground pixel near the region center.
                center=int(np.argmin((ys-ys.mean())**2+(xs-xs.mean())**2));y,x=ys[center],xs[center]
                angle=rng.uniform(0,np.pi);length=np.hypot(mask.shape[0],mask.shape[1])
                a=(y-np.sin(angle)*length,x-np.cos(angle)*length);b=(y+np.sin(angle)*length,x+np.cos(angle)*length)
                line=_band_line(mask.shape,a,b,max(.6,np.sqrt(areas[index])*(.01+.07*strength)))
                result[(labels==index+1)&line]=False
    elif name=='merge':
        labels,areas=_regions(mask)
        if len(areas)>=2:
            first=int(rng.integers(1,len(areas)+1));one=labels==first
            distance,indices=ndimage.distance_transform_edt(~one,return_indices=True)
            eligible=(labels!=0)&~one
            y,x=np.unravel_index(np.argmin(np.where(eligible,distance,np.inf)),mask.shape)
            end=(indices[0,y,x],indices[1,y,x]);width=scale*(.02+.12*strength)
            result|=_band_line(mask.shape,(y,x),end,width)
    elif name=='resample':
        factor=max(2,int(round(scale*(.04+.4*strength))))
        factor=min(factor,max(2,min(mask.shape)))
        offset=rng.integers(0,factor,size=2)
        shifted=ndimage.shift(mask.astype(float),offset,order=0,mode='constant')
        low=ndimage.uniform_filter(shifted,size=factor,mode='constant')[::factor,::factor]
        expanded=np.repeat(np.repeat(low>=.5,factor,0),factor,1)[:mask.shape[0],:mask.shape[1]]
        result=ndimage.shift(expanded.astype(np.uint8),-offset,order=0,mode='constant').astype(bool)
    else:raise ValueError(f'Unknown synthetic v2 operation: {name}')
    return result&valid


def _measure(mask,target,valid):
    tp=int((mask&target).sum());fp=int((mask&~target&valid).sum());fn=int((~mask&target).sum())
    union=tp+fp+fn
    return dict(iou=float(tp/union) if union else 1.,fp_pixels=fp,fn_pixels=fn,
                changed_fraction=float((fp+fn)/max(int(valid.sum()),1)),
                fp_fraction=float(fp/max(int(valid.sum()),1)))


def _difficulty(seed,epoch,patch_id,replica):
    rng=np.random.default_rng(np.random.SeedSequence([_VERSION_SEED,seed,epoch,patch_id]))
    bands=['medium','medium','strong','identity' if (epoch+patch_id)%5==0 else 'light']
    return bands[int(rng.permutation(4)[replica])]


def generate_mask(target,valid,seed,epoch,patch_id,replica,domain='train'):
    """Return mask and truthful native-resolution severity metadata.

    Empty targets use false-positive area bands. If quantization or geometry
    prevents acceptance, return the closest candidate after at most 16 attempts.
    Stress compositions never enter the training/primary recipe pool.
    """
    target=_binary(target,'target');valid=_binary(valid,'valid')
    if target.shape!=valid.shape:raise ValueError('Matching target and validity shapes required')
    for name,value in (('seed',seed),('epoch',epoch),('patch_id',patch_id),('replica',replica)):
        if type(value) is not int or value<0:raise ValueError(f'Nonnegative integer {name} required')
    if replica>=4:raise ValueError('Four replicas indexed0–3 required')
    if domain not in ('train','primary','stress'):raise ValueError('Unknown synthetic domain')
    target=target&valid
    band=_difficulty(seed,epoch,patch_id,replica)
    meta=dict(generator=VERSION,domain=domain,requested_band=band,recipe=[],attempts=0,
              in_band=False,fallback=None,metric='iou' if target.any() else 'fp_fraction')
    if not valid.any():return target.copy(),{**meta,**_measure(target,target,valid), 'fallback':'no_valid_pixels'}
    if band=='identity':return target.copy(),{**meta,**_measure(target,target,valid),'in_band':True}
    recipes=_STRESS_RECIPES if domain=='stress' else _TRAIN_RECIPES
    rng=np.random.default_rng(np.random.SeedSequence([_VERSION_SEED,seed,epoch,patch_id,replica,1 if domain=='stress' else 0]))
    lo,hi=(_BANDS if target.any() else _EMPTY_BANDS)[band]
    best=None;best_distance=float('inf');requested=recipes[int(rng.integers(len(recipes)))]
    # Alternate recipes after the first few tries to avoid discrete component
    # sizes making a difficulty unattainable for the whole sample.
    for attempt in range(1,17):
        recipe=requested if attempt<=4 else recipes[int(rng.integers(len(recipes)))]
        strength=float(rng.uniform(.02,1.))
        candidate=target.copy()
        for operation in recipe:candidate=apply_operation(candidate,target,valid,rng,operation,strength)
        values=_measure(candidate,target,valid);score=values[meta['metric']]
        accepted=lo<=score<=hi and not (meta['metric']=='iou' and band!='light' and score==hi)
        distance=max(lo-score,score-hi,0.)
        detail={**meta,**values,'recipe':list(recipe),'requested_recipe':list(requested),'strength':strength,
                'attempts':attempt,'in_band':bool(accepted)}
        if accepted:return candidate,detail
        if distance<best_distance:
            best,best_distance=(candidate,detail),distance
    mask,detail=best;detail.update(attempts=16,fallback='closest_candidate')
    return mask,detail
