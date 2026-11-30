"""Spectral SAM bridge for SAMRefiner, reused from the validated HyperFree experiment."""
from types import MethodType
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from HyperFree import HyperFree_model_registry, HyperFree_Predictor
from HyperFree.automatic_mask_generator import SamAutomaticMaskGenerator
from segment_anything.modeling.sam import Sam as RefinerSam
from segment_anything.utils.transforms import ResizeLongestSide

BANDS = ['B02','B03','B04','B05','B06','B07','B08','B8A','B11','B12']
WAVELENGTHS = [490.,560.,665.,705.,740.,783.,842.,865.,1610.,2190.]


def median_inputs(dataset, patch):
    series=np.load(Path(dataset)/f'DATA_S2/S2_{patch}.npy',mmap_mode='r')
    assert series.ndim==4 and series.shape[1:]==(10,128,128)
    median=np.median(series.astype(np.float32),axis=0)
    assert np.isfinite(median).all() and float(median.max())>0
    rgb=median[[2,1,0]]
    lo=np.percentile(rgb,2,axis=(-2,-1),keepdims=True)
    hi=np.percentile(rgb,98,axis=(-2,-1),keepdims=True)
    rgb=(np.clip((rgb-lo)/np.maximum(hi-lo,1e-6),0,1).transpose(1,2,0)*255).round().astype(np.uint8)
    return rgb,median.transpose(1,2,0).copy(),len(series)


def load_hyperfree(config,device):
    # mmap and meta construction avoid holding two full Huge models in host RAM.
    state=torch.load(config['sam_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    with torch.device('meta'):
        model=HyperFree_model_registry[config['sam_model']](checkpoint=None,image_size=1024,
            encoder_global_attn_indexes=-1,merge_indexs=None)
    # Contrastive training branch is absent from the published checkpoint and
    # is never called by ImageEncoderViT.forward or the mask decoder.
    model.image_encoder.contras_modules = torch.nn.ModuleList()
    expected=model.state_dict()
    missing=sorted(set(expected)-set(state)); assert not missing, ('Missing pretrained weights',missing)
    interpolated={}; selected={}
    for key,target in expected.items():
        value=state[key]
        if value.shape!=target.shape:
            interpolated[key]={'checkpoint_shape':list(value.shape),'model_shape':list(target.shape)}
            if 'rel_pos' in key:
                value=F.interpolate(value[None,None],size=tuple(target.shape))[0,0]
            elif 'pos_embed' in key:
                value=F.interpolate(value.permute(0,3,1,2),size=target.shape[1:3],mode='nearest').permute(0,2,3,1)
            elif 'weight_bank' in key:
                value=F.interpolate(value,size=target.shape[2:],mode='nearest')
            else: raise AssertionError(('Unexpected parameter mismatch',key,value.shape,target.shape))
        selected[key]=value
    model.load_state_dict(selected,strict=True,assign=True)
    model.to(device).eval().requires_grad_(False)
    model.forward_with_image_embeddings=MethodType(RefinerSam.forward_with_image_embeddings,model)
    model.loading_audit={'all_active_keys_loaded':True,'active_keys':len(expected),
        'missing_keys':missing,'removed_unused_branch':'image_encoder.contras_modules (contrastive feature conversion only)',
        'ignored_unused_checkpoint_keys':sorted(set(state)-set(expected)),
        'official_parameter_interpolations':interpolated}
    return model


class SpectralPredictor(HyperFree_Predictor):
    """Preserve the RGB-facing refinement API; encode the bound ten-band patch."""
    def __init__(self,model,config):
        super().__init__(model); self.config=config;self.spectral=None;self.rgb=None

    def bind_image(self,rgb,spectral):
        assert spectral.shape==(*rgb.shape[:2],10) and np.isfinite(spectral).all()
        self.rgb=rgb;self.spectral=spectral
        self.spectral_digest=hashlib.sha256(spectral.tobytes()).hexdigest()

    @torch.no_grad()
    def set_image(self,image,**kwargs):
        assert self.spectral is not None, 'Bind a ten-band patch before inference'
        assert image.shape==self.rgb.shape and np.array_equal(image,self.rgb), 'RGB context changed'
        super().set_image(self.spectral,test_mode=True,spectral_lengths=self.config['spectral_wavelengths_nm'],
            GSD=[self.config['encoder_gsd_m']])
        assert set(self.model.image_encoder.last_indices[0])==set(range(10)), 'A spectral band was omitted'
        assert self.features.shape==(1,256,64,64) and torch.isfinite(self.features).all()

    def predict(self,**kwargs):
        # Native HyperFree returns BxK tensors; PromptMoE expects KxHxW NumPy.
        return tuple(v[0].detach().cpu().numpy() for v in super().predict(**kwargs))


@torch.inference_mode()
def verify_native_decoder(predictor):
    """Check points, boxes and mask priors against the native HyperFree API."""
    model=predictor.model
    native=HyperFree_Predictor(model)
    native.features=predictor.features;native.is_image_set=True
    native.input_size=predictor.input_size;native.original_size=predictor.original_size
    points=torch.tensor([[[320.,320.],[720.,720.]]],device=model.device)
    labels=torch.tensor([[1,0]],device=model.device)
    box=torch.tensor([[160.,160.,880.,880.]],device=model.device)
    prior=torch.zeros((1,1,256,256),device=model.device); prior[:,:,80:176,80:176]=1.
    checks={}
    for name,ps,bs,ms in [('point',(points,labels),None,None),('box',None,box,None),
                           ('mask',None,None,prior),('combined',(points,labels),box,prior)]:
        record={'image':torch.empty((3,*predictor.input_size),device=model.device),
            'original_size':predictor.original_size}
        if ps:record.update(point_coords=ps[0],point_labels=ps[1])
        if bs is not None:record['boxes']=bs
        if ms is not None:record['mask_inputs']=ms
        expected=native.predict_torch(ps[0] if ps else None,ps[1] if ps else None,boxes=bs,mask_input=ms,
            multimask_output=True,return_logits=True)
        actual=model.forward_with_image_embeddings(predictor.features,[record],multimask_output=True)[0]
        diffs={k:float((actual[k]-ref).abs().max()) for k,ref in zip(['masks','iou_predictions','low_res_logits'],expected)}
        assert all(v==0 for v in diffs.values()),(name,diffs)
        checks[name]=diffs
    # Validate the complete encoding path against a fresh native predictor,
    # then perturb one SWIR band to demonstrate use beyond RGB.
    original_features=predictor.features
    native.set_image(predictor.spectral,test_mode=True,
        spectral_lengths=predictor.config['spectral_wavelengths_nm'],GSD=[predictor.config['encoder_gsd_m']])
    encoder_difference=float((native.features-original_features).abs().max())
    assert encoder_difference==0., encoder_difference
    altered=predictor.spectral.copy();altered[:,:,8]*=.5
    native.set_image(altered,test_mode=True,
        spectral_lengths=predictor.config['spectral_wavelengths_nm'],GSD=[predictor.config['encoder_gsd_m']])
    swir_difference=float((native.features-original_features).abs().max())
    assert swir_difference>1e-5, 'SWIR band did not affect the embedding'
    return {'native_encoder_max_absolute_difference':encoder_difference,
        'swir_B11_halved_max_embedding_difference':swir_difference,
        'native_decoder_exact_parity':checks,'ten_input_bands_used':True,
        'used_band_indices':sorted(set(model.image_encoder.last_indices[0])),
        'embedding_shape':list(predictor.features.shape),'spectral_sha256':predictor.spectral_digest,
        'input_min':float(predictor.spectral.min()),'input_max':float(predictor.spectral.max()),
        'checkpoint_loading':model.loading_audit}
