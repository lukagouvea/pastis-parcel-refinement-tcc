from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .vendor.inference import mask2bbox
from parcel_hrnet.data import temporal_settings,temporal_metadata
import json


def rgb_uint8(image):
    value=image.detach().cpu().numpy() if isinstance(image,torch.Tensor) else np.asarray(image)
    if value.ndim!=3 or value.shape[0]!=3:
        raise ValueError('Expected percentile-normalized RGB [3,H,W]')
    return np.clip(np.rint(value.transpose(1,2,0).astype(np.float32)*255),0,255).astype(np.uint8)


def normalized_image(image):
    """Shared train/inference normalization, with exact historical RGB rounding."""
    image=torch.as_tensor(image,dtype=torch.float32)
    if image.ndim!=3 or image.shape[0] not in (3,10) or not torch.isfinite(image).all():
        raise ValueError('Expected finite percentile-normalized image [3|10,H,W]')
    indices=[0,1,2] if image.shape[0]==3 else [2,1,0]
    rgb=torch.from_numpy(rgb_uint8(image[indices])).permute(2,0,1).float()
    rgb=(rgb-rgb.new_tensor([123.675,116.28,103.53])[:,None,None])/rgb.new_tensor([58.395,57.12,57.375])[:,None,None]
    if image.shape[0]==3:return rgb
    result=(image.cpu().clone()-.5)/.5
    result[indices]=rgb
    return result


def crop_triplet(sample,model_size=256,pad_width=20,augment=False):
    coarse=sample['coarse_mask'].bool()
    h,w=coarse.shape
    if coarse.any():
        x0,y0,x1,y1=mask2bbox(coarse.numpy())
        x0,y0,x1,y1=max(0,x0-pad_width),max(0,y0-pad_width),min(w,x1+pad_width),min(h,y1+pad_width)
    else:
        x0,y0,x1,y1=0,0,w,h
    rgb=normalized_image(sample['image'])
    def resize(value,mode):
        return F.interpolate(value[None,:,y0:y1,x0:x1].float(),size=(model_size,model_size),mode=mode,
                             **({'align_corners':False} if mode=='bilinear' else {}))[0]
    result=dict(image=resize(rgb,'bilinear'),coarse_mask=resize(coarse[None],'bilinear')>=.5,
                target=resize(sample['target'][None],'nearest')>=.5,
                valid_mask=resize(sample['valid_mask'][None],'nearest')>=.5)
    if augment:
        rotation=int(torch.randint(4,()).item());flip=bool(torch.rand(())<.5)
        result={k:torch.rot90(v,rotation,(-2,-1)) for k,v in result.items()}
        if flip:result={k:v.flip(-1) for k,v in result.items()}
    result['patch_id']=int(sample['metadata']['patch_id'])
    return result


class SegRefinerDataset(Dataset):
    def __init__(self,coarse_run,rows,augment=False,model_size=256,pad_width=20,temporal_mode=None,image_channels=3,coarse_root=None,load_coarse=True):
        if image_channels not in (3,10):raise ValueError('Only RGB or ten bands supported')
        self.image_channels=image_channels
        self.coarse_run=Path(coarse_run)
        self.coarse_root=Path(coarse_root) if coarse_root is not None else self.coarse_run
        self.load_coarse=load_coarse
        self.rows=rows
        self.augment=augment
        self.model_size=model_size;self.pad_width=pad_width
        manifest=self.coarse_run/'inputs/manifest.json'
        cached_mode=json.loads(manifest.read_text()).get('temporal_mode','first') if manifest.exists() else 'first'
        self.temporal_mode=temporal_settings({'temporal_mode':temporal_mode or cached_mode})
        if self.temporal_mode!=cached_mode:raise ValueError('SegRefiner must use the same temporal cache as HRNet')
        self.patch_ids=[r['patch_id'] for r in rows]
        if len(set(self.patch_ids))!=len(self.patch_ids):raise ValueError('Duplicate patch IDs')

    def __len__(self):return len(self.rows)

    def native(self,index):
        row=self.rows[index];pid=row['patch_id']
        image=np.load(self.coarse_run/'inputs/images'/f'{pid}.npy',allow_pickle=False)
        if image.shape[0]!=10:raise ValueError('Expected ten cached PASTIS bands')
        image=(image[[2,1,0]] if self.image_channels==3 else image).astype(np.float32)
        low,high=np.percentile(image,[2,98],axis=(1,2),keepdims=True)
        image=np.clip((image-low)/np.maximum(high-low,1e-6),0,1).astype(np.float32)
        encoded=np.load(self.coarse_run/'inputs/targets'/f'{pid}.npy',allow_pickle=False)
        base=self.coarse_root/'coarse/official_out_of_fold'
        coarse=np.load(base/'masks'/f'{pid}.npy',allow_pickle=False) if self.load_coarse else np.zeros(encoded.shape,np.uint8)
        probability=np.load(base/'probabilities'/f'{pid}.npy',allow_pickle=False)[1] if self.load_coarse else np.zeros(encoded.shape,np.float32)
        if not np.isin(coarse,[0,1]).all() or not np.isin(encoded,[0,1,2,19]).all():
            raise ValueError(f'Invalid binary coarse or encoded target: {pid}')
        if coarse.shape!=encoded.shape or image.shape[1:]!=coarse.shape or probability.shape!=coarse.shape:
            raise ValueError(f'Spatial mismatch: {pid}')
        return dict(image=torch.from_numpy(image),coarse_mask=torch.from_numpy(coarse.astype(bool)),
                    coarse_probability=probability,target=torch.from_numpy(encoded==1),
                    valid_mask=torch.from_numpy(encoded!=19),encoded_target=encoded,
                    metadata=dict(patch_id=pid,geographic_fold=row['fold'],**temporal_metadata(self.temporal_mode,row['dates'])))

    def __getitem__(self,index):
        return crop_triplet(self.native(index),self.model_size,self.pad_width,self.augment)
