"""Photometry on percentile-scaled bands, independent of geometry RNG."""
import hashlib
import math
import torch


def validate_photometric(settings):
    if settings is None:return
    if set(settings)!={'probability','brightness','contrast'}:raise ValueError('Explicit photometric settings required')
    if any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in settings.values()):raise ValueError('Finite settings required')
    if not 0<=settings['probability']<=1 or any(not 0<=settings[k]<1 for k in ('brightness','contrast')):
        raise ValueError('Photometric factors must be mild nonnegative ranges below one')


def photometric_parameters(settings,seed,epoch,patch_id):
    validate_photometric(settings)
    if settings is None:return 1.,1.
    key=f'{int(seed)}:{int(epoch)}:{int(patch_id)}'.encode()
    local_seed=int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),'little')%(2**63)
    generator=torch.Generator().manual_seed(local_seed)
    draws=torch.rand(3,generator=generator).tolist()
    if draws[0]>=settings['probability']:return 1.,1.
    return (1+(2*draws[1]-1)*settings['brightness'],1+(2*draws[2]-1)*settings['contrast'])


def adjust_photometric(image,brightness,contrast):
    value=image.float()*brightness
    mean=value.mean((-2,-1),keepdim=True)
    return ((value-mean)*contrast+mean).clamp(0,1)


def model_photometric(image,mode,parameters):
    brightness,contrast=parameters
    if brightness==1 and contrast==1:return image
    mean=image.new_full((image.shape[0],1,1),.5);std=mean.clone()
    indices=[0,1,2] if mode=='rgb' else [2,1,0]
    mean[indices,0,0]=image.new_tensor([.485,.456,.406])
    std[indices,0,0]=image.new_tensor([.229,.224,.225])
    unit_image=image*std+mean
    return (adjust_photometric(unit_image,brightness,contrast)-mean)/std
