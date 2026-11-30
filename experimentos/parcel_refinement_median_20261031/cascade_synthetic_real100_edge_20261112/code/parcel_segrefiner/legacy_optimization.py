"""Discrete corruption, void-aware original losses, and selective unfreezing."""
import torch
import torch.nn.functional as F


def q_sample(target, coarse, valid, timesteps, generator=None):
    """Official GT/coarse Bernoulli mixture. Void always uses coarse, never GT."""
    probs = torch.linspace(.8,0,6,device=target.device)[timesteps][:,None,None,None]
    transition = torch.rand(target.shape,device=target.device,generator=generator)<probs
    return torch.where(transition & valid.bool(),target,coarse).float()


class DenoisingLoss(torch.nn.Module):
    """BCE + 5*L1 of smoothed Sobel magnitudes (official default), excluding void."""
    def __init__(self, texture_weight=5.):
        super().__init__();self.texture_weight=texture_weight
        self.register_buffer('sobel_x',torch.tensor([[1.,0,-1],[2,0,-2],[1,0,-1]])[None,None]/4)
        self.register_buffer('sobel_y',torch.tensor([[1.,2,1],[0,0,0],[-1,-2,-1]])[None,None]/4)
    def texture(self,x):
        x=F.avg_pool2d(x,3,stride=1,padding=1)
        gx=F.conv2d(x,self.sobel_x,padding=1);gy=F.conv2d(x,self.sobel_y,padding=1)
        return torch.sqrt(gx.square()+gy.square()+1e-4)
    def forward(self,logits,target,valid):
        logits=logits.float();target=target.float();valid=valid.bool()
        target=torch.where(valid,target,torch.zeros_like(target))
        bce_map=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
        bce=(bce_map*valid).sum()/valid.sum().clamp_min(1)
        # Smoothing 3x3 followed by Sobel 3x3 has 5x5 support. Mask the entire
        # void neighborhood, not just its center, to avoid invalid-label gradients.
        texture_valid=F.max_pool2d((~valid).float(),5,1,2)==0
        texture_map=(self.texture(logits.sigmoid())-self.texture(target)).abs()
        texture=(texture_map*texture_valid).sum()/texture_valid.sum().clamp_min(1)
        total=bce+self.texture_weight*texture
        return total,{'loss':float(total.detach()),'bce':float(bce.detach()),'texture':float(texture.detach()),
                      'valid_pixels':int(valid.sum()),'texture_pixels':int(texture_valid.sum())}


def configure_stage(model, stage):
    """decoder -> late_encoder; full is an explicit ablation, never automatic."""
    if stage not in ('decoder','late_encoder','full'): raise ValueError(stage)
    net=model.denoise_model
    for name,p in net.named_parameters():
        encoder=name.startswith('input_blocks.')
        late=encoder and int(name.split('.')[1])>=len(net.input_blocks)-6
        p.requires_grad_(name=='input_blocks.0.0.extra_weight' or not encoder or stage=='full' or (stage=='late_encoder' and late))
    return {name:sum(p.numel() for p in net.parameters() if p.requires_grad==flag)
            for name,flag in [('trainable',True),('frozen',False)]}


def build_optimizer(model, learning_rate, encoder_learning_rate, weight_decay, optimizer='adamw'):
    # Keep all groups from the start. Frozen parameters have no gradients/state;
    # unfreezing retains accumulated Adam moments for already trained modules.
    encoder=[];denoiser=[];spectral=[]
    for name,p in model.denoise_model.named_parameters():
        if name=='input_blocks.0.0.extra_weight':spectral.append(p)
        else:(encoder if name.startswith('input_blocks.') else denoiser).append(p)
    groups=[{'params':denoiser,'lr':learning_rate,'name':'denoiser'},
            {'params':encoder,'lr':encoder_learning_rate,'name':'encoder'}]
    if spectral:groups.append({'params':spectral,'lr':learning_rate,'name':'spectral'})
    if optimizer=='adamw':return torch.optim.AdamW(groups,weight_decay=weight_decay)
    if optimizer=='sgd':return torch.optim.SGD(groups,lr=learning_rate,momentum=.9,nesterov=True,weight_decay=weight_decay)
    raise ValueError(f'Unsupported optimizer: {optimizer}')


class PlateauController:
    def __init__(self,stage='decoder',unfreeze=True,unfreeze_patience=5,patience=12,min_epochs=5,min_delta=1e-4):
        self.stage=stage;self.unfreeze=unfreeze;self.unfreeze_patience=unfreeze_patience
        self.patience=patience;self.min_epochs=min_epochs;self.min_delta=min_delta
        self.best=-float('inf');self.wait=0;self.stage_start=0
    def update(self,score,epoch):
        improved=score>self.best+self.min_delta
        if improved: self.best=score;self.wait=0
        else: self.wait+=1
        action='continue'
        if self.unfreeze and self.stage=='decoder' and self.wait>=self.unfreeze_patience and epoch-self.stage_start>=self.min_epochs:
            self.stage='late_encoder';self.wait=0;self.stage_start=epoch;action='unfreeze'
        elif self.wait>=self.patience: action='stop'
        return improved,action


def accumulation_weight(batch_examples, batch_index, epoch_examples, batch_size, accumulation_steps):
    """Sample-weighted accumulation, including a short final DataLoader batch."""
    window_start = (batch_index // accumulation_steps) * accumulation_steps * batch_size
    window_examples = min(batch_size * accumulation_steps, epoch_examples - window_start)
    return batch_examples / window_examples
