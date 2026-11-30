"""LR SegRefiner with no positive-area bypass and native probability export."""
from pathlib import Path
import numpy as np
import torch
from .data import normalized_image
from .spectral import SpectralInputConv
from .vendor.unet import DenoiseUNet
from .vendor.inference import p_sample_loop,p_sample,_get_object_input,_do_paste_mask

MODEL_CONFIG=dict(in_channels=4,out_channels=1,model_channels=128,num_res_blocks=2,
                  num_heads=4,num_heads_upsample=-1,attention_strides=(16,32),learn_time_embd=True,
                  channel_mult=(1,1,2,2,4,4),dropout=0.)


class SegRefinerLR(torch.nn.Module):
    p_sample_loop=p_sample_loop
    p_sample=p_sample
    _get_object_input=_get_object_input

    def __init__(self,checkpoint,device='cuda',model_size=256,pad_width=20,image_channels=3):
        super().__init__()
        if model_size<64 or model_size%32 or pad_width<0:raise ValueError('Invalid crop settings')
        if image_channels not in (3,10):raise ValueError('Only RGB or ten bands supported')
        self.image_channels=image_channels
        self.test_cfg=dict(model_size=model_size,pad_width=pad_width)
        self.denoise_model=DenoiseUNet(**MODEL_CONFIG)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        state={k.removeprefix('module.'):v for k,v in payload.get('state_dict',payload).items()}
        prefix='denoise_model.'
        buffers={'loss_texture.sobel.conv_x.weight','loss_texture.sobel.conv_y.weight'}
        if any(not k.startswith(prefix) and k not in buffers for k in state):
            raise ValueError('Unexpected pretrained checkpoint keys')
        self.denoise_model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
        if image_channels==10:
            self.denoise_model.input_blocks[0][0]=SpectralInputConv(self.denoise_model.input_blocks[0][0])
        self.betas_cumprod=np.linspace(.8,0,6)
        self.betas_cumprod_prev=np.insert(self.betas_cumprod[:-1],0,1)
        self.num_timesteps=6
        self.requires_grad_(False)
        self.to(device).eval()

    @torch.inference_mode()
    def refine(self,image,coarse_mask,seed=42):
        coarse=np.asarray(coarse_mask,dtype=bool)
        tensor=normalized_image(image)
        if coarse.ndim!=2 or tensor.shape[1:]!=coarse.shape or tensor.shape[0]!=getattr(self,'image_channels',3):
            raise ValueError('Image/coarse channel or spatial mismatch')
        # Confirmed behavior: empty masks remain empty and are still evaluated.
        if not coarse.any():return coarse.copy(),np.zeros(coarse.shape,dtype=np.float32)
        device=next(self.parameters()).device
        tensor=tensor[None].to(device)
        shape=(*coarse.shape,tensor.shape[1])
        meta=[dict(img_shape=shape,ori_shape=shape)]
        images,masks,coords=self._get_object_input(tensor,coarse[None],meta,device)
        devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            result,_=self.p_sample_loop([(masks,images,None)],list(range(6))[::-1],device,use_last_step=True)
        probability=_do_paste_mask(result,coords,meta)[0].float().cpu().numpy()
        return probability>=.5,probability
