from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from parcel_hrnet.data import temporal_metadata
from .augmentation import validate_photometric,photometric_parameters,model_photometric

RGB=(2,1,0)
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)


def prepare_image(raw,mode):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=3 or raw.shape[0]!=10 or not np.isfinite(raw).all():raise ValueError('Expected finite ten-band median')
    if mode not in ('rgb','10bands'):raise ValueError('Unknown input mode')
    low,high=np.percentile(raw,[2,98],axis=(1,2),keepdims=True)
    image=torch.from_numpy(np.clip((raw-low)/np.maximum(high-low,1e-6),0,1).astype(np.float32))
    display=image[list(RGB)].clone()
    if mode=='rgb':return (display-display.new_tensor(MEAN)[:,None,None])/display.new_tensor(STD)[:,None,None],display
    mean=image.new_full((10,1,1),.5);std=mean.clone()
    mean[list(RGB),0,0]=image.new_tensor(MEAN);std[list(RGB),0,0]=image.new_tensor(STD)
    return (image-mean)/std,display


class CascadeDataset(Dataset):
    def __init__(self,coarse_run,rows,mode,augment=False,photometric=None,seed=42,load_coarse=True,input_run=None):
        validate_photometric(photometric)
        self.photometric=photometric;self.seed=seed;self.epoch=0
        self.root=Path(coarse_run);self.rows=rows;self.mode=mode;self.augment=augment;self.load_coarse=load_coarse
        self.input_root=Path(input_run) if input_run is not None else self.root
        self.patch_ids=[r['patch_id'] for r in rows]
        if len(set(self.patch_ids))!=len(rows):raise ValueError('Duplicate patch')
    def __len__(self):return len(self.rows)
    def set_epoch(self,epoch):
        if type(epoch) is not int or epoch<0:raise ValueError('Invalid augmentation epoch')
        self.epoch=epoch
    def native(self,index):
        row=self.rows[index];pid=row['patch_id'];root=self.root
        image,display=prepare_image(np.load(self.input_root/f'inputs/images/{pid}.npy',allow_pickle=False),self.mode)
        encoded=np.load(self.input_root/f'inputs/targets/{pid}.npy',allow_pickle=False)
        base=root/'coarse/official_out_of_fold'
        coarse=np.load(base/f'masks/{pid}.npy',allow_pickle=False) if self.load_coarse else np.zeros(encoded.shape,np.uint8)
        probability=np.load(base/f'probabilities/{pid}.npy',allow_pickle=False)[1] if self.load_coarse else np.zeros(encoded.shape,np.float32)
        if not np.isin(encoded,[0,1,2,19]).all() or not np.isin(coarse,[0,1]).all():raise ValueError('Invalid binary labels')
        if image.shape[1:]!=encoded.shape or coarse.shape!=encoded.shape or probability.shape!=encoded.shape:raise ValueError('Spatial mismatch')
        return dict(model_image=image,image=display,coarse_mask=torch.from_numpy(coarse.astype(bool)),coarse_probability=probability,
                    encoded_target=encoded,target=torch.from_numpy(encoded==1),valid_mask=torch.from_numpy(encoded!=19),
                    metadata=dict(patch_id=pid,geographic_fold=row['fold'],**temporal_metadata('median',row['dates'])))
    def __getitem__(self,index):
        sample=self.native(index)
        result=dict(image=sample['model_image'],coarse_mask=sample['coarse_mask'][None].float()*2-1,
                    target=sample['target'][None].float(),valid_mask=sample['valid_mask'][None])
        if self.augment:
            rotation=int(torch.randint(4,()).item());flip_h=bool(torch.rand(())<.5);flip_v=bool(torch.rand(())<.5)
            result={k:torch.rot90(v,rotation,(-2,-1)) for k,v in result.items()}
            if flip_h:result={k:v.flip(-1) for k,v in result.items()}
            if flip_v:result={k:v.flip(-2) for k,v in result.items()}
            if self.photometric is not None:
                parameters=photometric_parameters(self.photometric,self.seed,self.epoch,sample['metadata']['patch_id'])
                result['image']=model_photometric(result['image'],self.mode,parameters)
        result['patch_id']=sample['metadata']['patch_id']
        return result
