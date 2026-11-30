"""Original three-class HRNet OOF masks and targets, with void retained."""
import numpy as np
import torch
import torch.nn.functional as F
from parcel_hrnet.data import temporal_metadata
from .data import CascadeDataset,prepare_image
from .augmentation import photometric_parameters,model_photometric


def signed_one_hot(classes):
    return F.one_hot(torch.as_tensor(np.asarray(classes).astype(np.int64)),3).permute(2,0,1).float()*2-1


class ThreeClassDataset(CascadeDataset):
    def native(self,index):
        row=self.rows[index];pid=row['patch_id'];root=self.root
        image,display=prepare_image(np.load(root/f'inputs/images/{pid}.npy',allow_pickle=False),self.mode)
        encoded=np.load(root/f'inputs/targets/{pid}.npy',allow_pickle=False)
        base=root/'coarse/official_out_of_fold'
        classes=np.load(base/f'classes/{pid}.npy',allow_pickle=False)
        probability=np.load(base/f'probabilities/{pid}.npy',allow_pickle=False)
        if encoded.ndim!=2 or classes.shape!=encoded.shape or image.shape[1:]!=encoded.shape or probability.shape!=(3,*encoded.shape):
            raise ValueError('Three-class spatial mismatch')
        if not np.isin(encoded,[0,1,2,19]).all() or not np.isin(classes,[0,1,2]).all():raise ValueError('Invalid three-class labels')
        if not np.isfinite(probability).all() or not np.array_equal(classes,probability.argmax(0)):
            raise ValueError('HRNet OOF classes and probabilities disagree')
        return dict(model_image=image,image=display,encoded_target=encoded,target=torch.from_numpy(encoded.astype(np.int64)),
                    valid_mask=torch.from_numpy(encoded!=19),coarse_classes=classes,
                    coarse_mask=torch.from_numpy(classes==1),coarse_input=signed_one_hot(classes),
                    coarse_probability=probability[1],coarse_probabilities=probability,
                    metadata=dict(patch_id=pid,geographic_fold=row['fold'],**temporal_metadata('median',row['dates'])))

    def __getitem__(self,index):
        sample=self.native(index)
        result=dict(image=sample['model_image'],coarse_mask=sample['coarse_input'],target=sample['target'],valid_mask=sample['valid_mask'])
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
