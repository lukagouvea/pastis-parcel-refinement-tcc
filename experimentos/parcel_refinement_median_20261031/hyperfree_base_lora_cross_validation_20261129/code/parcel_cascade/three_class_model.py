"""Three-class recurrent CascadePSP variant; upstream binary vendor unchanged."""
import torch
from torch import nn
import torch.nn.functional as F
from .model import build_model as build_binary_model


def expand_feedback_conv(layer,image_channels):
    if layer.in_channels!=image_channels+3 or layer.groups!=1:raise ValueError('Expected three scalar feedback slots')
    result=nn.Conv2d(image_channels+9,layer.out_channels,layer.kernel_size,layer.stride,layer.padding,
                     dilation=layer.dilation,bias=layer.bias is not None,device=layer.weight.device,dtype=layer.weight.dtype)
    with torch.no_grad():
        result.weight.zero_();result.weight[:,:image_channels]=layer.weight[:,:image_channels]
        for i in range(3):result.weight[:,image_channels+3*i+1]=layer.weight[:,image_channels+i]
        if layer.bias is not None:result.bias.copy_(layer.bias)
    return result


def expand_classifier(layer):
    if layer.out_channels!=1 or layer.groups!=1:raise ValueError('Expected binary classifier')
    result=nn.Conv2d(layer.in_channels,3,layer.kernel_size,layer.stride,layer.padding,
                     dilation=layer.dilation,bias=True,device=layer.weight.device,dtype=layer.weight.dtype)
    with torch.no_grad():
        result.weight.zero_();result.bias.zero_();result.weight[1]=layer.weight[0]
        if layer.bias is not None:result.bias[1]=layer.bias[0]
        result.bias[2]=-4.
    return result


class ThreeClassCascade(nn.Module):
    def __init__(self,binary):
        super().__init__()
        self.image_channels=binary.image_channels
        for name,module in binary.named_children():self.add_module(name,module)
        self.feats.conv1=expand_feedback_conv(self.feats.conv1,self.image_channels)
        self.final_28[-1]=expand_classifier(self.final_28[-1])
        self.final_56[-1]=expand_classifier(self.final_56[-1])
        self.final_21=expand_classifier(self.final_21)

    def forward(self,image,coarse):
        if image.ndim!=4 or image.shape[1]!=self.image_channels or coarse.shape!=(image.shape[0],3,*image.shape[2:]):
            raise ValueError('Expected image and three-channel signed one-hot coarse')
        outputs={};s8=s4=None
        def emit(name,logits):
            outputs['out_'+name]=logits;outputs['pred_'+name]=logits.softmax(1)
        for iteration in range(3):
            feedback=(coarse,coarse,coarse) if iteration==0 else ((coarse,s8,s8) if iteration==1 else (coarse,s8,s4))
            features,f1,f2=self.feats(torch.cat((image,*feedback),1));p=self.psp(features)
            logit8=F.interpolate(self.final_28(p),scale_factor=8,mode='bilinear',align_corners=False)
            emit(('28','28_2','28_3')[iteration],logit8)
            if iteration<2:s8=torch.tanh(logit8)
            if iteration>=1:
                p=self.up_1(p,f2)
                logit4=F.interpolate(self.final_56(p),scale_factor=4,mode='bilinear',align_corners=False)
                emit('56' if iteration==1 else '56_2',logit4)
                if iteration==1:s4=torch.tanh(logit4)
            if iteration==2:
                p=self.up_2(p,f1);p=self.up_3(p,image)
                p=F.relu(self.final_11(torch.cat((p,image),1)),inplace=True)
                emit('224',self.final_21(p))
        return outputs


def build_three_class_model(checkpoint,mode,device='cpu'):
    binary=build_binary_model(checkpoint,mode,'cpu')
    return ThreeClassCascade(binary).to(device)
