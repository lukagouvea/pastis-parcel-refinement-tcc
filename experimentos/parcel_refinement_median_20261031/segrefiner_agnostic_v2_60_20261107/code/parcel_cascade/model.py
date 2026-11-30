"""Adapt instances of the unchanged local upstream CascadePSP implementation."""
import inspect
from pathlib import Path
import sys
import torch
from torch import nn

RGB=[2,1,0]


def _expand_conv(layer,channels,indices):
    expanded=nn.Conv2d(channels,layer.out_channels,layer.kernel_size,stride=layer.stride,padding=layer.padding,
                       dilation=layer.dilation,groups=layer.groups,bias=layer.bias is not None,device=layer.weight.device,dtype=layer.weight.dtype)
    with torch.no_grad():
        expanded.weight.zero_();expanded.weight[:,indices]=layer.weight
        if layer.bias is not None:expanded.bias.copy_(layer.bias)
    return expanded


def expand_ten_bands(model):
    if model.feats.conv1.in_channels!=6:raise ValueError('Expansion requires RGB model')
    model.feats.conv1=_expand_conv(model.feats.conv1,13,RGB+[10,11,12])
    indices=list(range(256))+[256+i for i in RGB]
    old=model.up_3.conv[0]
    bn=type(old)(266,eps=old.eps,momentum=old.momentum,affine=old.affine).to(old.running_mean.device)
    with torch.no_grad():
        for key in ('weight','bias','running_mean','running_var'):getattr(bn,key)[indices]=getattr(old,key)
        bn.num_batches_tracked.copy_(old.num_batches_tracked)
    model.up_3.conv[0]=bn
    model.up_3.conv[2]=_expand_conv(model.up_3.conv[2],266,indices)
    model.final_11=_expand_conv(model.final_11,42,list(range(32))+[32+i for i in RGB])
    model.image_channels=10
    return model


def build_model(checkpoint,mode,device='cpu'):
    vendor=Path(__file__).resolve().parent/'vendor'
    sys.path.insert(0,str(vendor))
    from models.psp.pspnet import PSPNet
    if not Path(inspect.getfile(PSPNet)).resolve().is_relative_to(vendor):raise ValueError('Cascade module resolved outside frozen vendor')
    model=PSPNet(sizes=(1,2,3,6),psp_size=2048,deep_features_size=1024,backend='resnet50',pretrained=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if 'state_dict' in state:state=state['state_dict']
    state={k.removeprefix('module.'):v for k,v in state.items()}
    model.load_state_dict(state,strict=True);model.image_channels=3
    if mode=='10bands':expand_ten_bands(model)
    elif mode!='rgb':raise ValueError('Unknown input mode')
    return model.to(device)
