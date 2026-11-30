"""Ten-band input preserving pretrained RGB/mask filters as immutable buffers."""
import torch
import torch.nn.functional as F


class SpectralInputConv(torch.nn.Module):
    """Natural PASTIS band order, then noisy mask; only seven new slices train."""
    def __init__(self, original):
        super().__init__()
        if not isinstance(original,torch.nn.Conv2d) or original.in_channels!=4 or original.groups!=1:
            raise ValueError('Expected an ordinary RGB + mask Conv2d')
        self.in_channels=11;self.out_channels=original.out_channels
        self.stride=original.stride;self.padding=original.padding;self.dilation=original.dilation
        self.register_buffer('rgb_mask_weight',original.weight.detach().clone())
        self.register_buffer('bias',None if original.bias is None else original.bias.detach().clone())
        self.extra_weight=torch.nn.Parameter(original.weight.new_zeros((original.out_channels,7,*original.kernel_size)))

    def forward(self,value):
        # PASTIS RGB is bands [2,1,0]; final channel is the diffusion mask.
        weight=torch.cat((self.rgb_mask_weight[:,[2,1,0]],self.extra_weight,self.rgb_mask_weight[:,3:4]),1)
        return F.conv2d(value,weight,self.bias,self.stride,self.padding,self.dilation)


def spectral_audit(model):
    layer=model.denoise_model.input_blocks[0][0]
    if not isinstance(layer,SpectralInputConv):return None
    return dict(extra_weight_l1_by_band=layer.extra_weight.detach().float().abs().sum((0,2,3)).cpu().tolist(),
                extra_weight_trainable=layer.extra_weight.requires_grad,
                additional_parameters=layer.extra_weight.numel())
