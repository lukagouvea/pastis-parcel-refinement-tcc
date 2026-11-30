from pathlib import Path
import sys
import numpy as np
import torch
from parcel_hrnet.engine import digest


def probability_from_logits(logits):
    z=np.asarray(logits,dtype=np.float32)
    if not np.isfinite(z).all():raise ValueError('Finite SAM logits required')
    p=1/(1+np.exp(-np.clip(z,-80,80)))
    p=np.where((z<=0)&(p>=.5),np.nextafter(np.float32(.5),np.float32(0)),p)
    p=np.where((z>0)&(p<=.5),np.nextafter(np.float32(.5),np.float32(1)),p).astype(np.float32)
    if not np.array_equal(p>=.5,z>0):raise ValueError('Native threshold mismatch')
    return p


class Backend:
    def __init__(self,root,backbone):
        import json
        self.root=Path(root);c=json.loads((self.root/'config.json').read_text());self.backbone=backbone
        sys.path[:0]=[str(self.root/'code/vendor'),*c['dependency_paths']]
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide
        from SAMRefiner.sam_refiner import sam_input_prepare
        self.prompts=sam_input_prepare
        checkpoint=c['checkpoints'][backbone]
        if digest(checkpoint['path'])!=checkpoint['sha256']:raise ValueError('SAM weights changed')
        torch.set_num_threads(4);torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.model=sam_model_registry[backbone](checkpoint=None)
        state=torch.load(checkpoint['path'],map_location='cpu',weights_only=True)
        self.model.load_state_dict(state,strict=True);del state
        self.model.to('cuda').eval().requires_grad_(False)
        self.resize=ResizeLongestSide(self.model.image_encoder.img_size)

    @torch.inference_mode()
    def encode(self,rgb):
        resized=self.resize.apply_image(np.asarray(rgb,dtype=np.uint8))
        image=torch.as_tensor(resized,device='cuda').permute(2,0,1).contiguous()
        embeddings=self.model.image_encoder(self.model.preprocess(image)[None])
        if embeddings.shape!=(1,256,64,64) or not torch.isfinite(embeddings).all():raise ValueError('Invalid SAM embedding')
        return image,embeddings

    @torch.inference_mode()
    def refine(self,encoding,coarse,strength,gamma,iterations):
        image,embeddings=encoding
        current=torch.as_tensor(np.asarray(coarse,dtype=np.uint8)[None],device='cuda')
        result={}
        for iteration in range(1,max(iterations)+1):
            inputs,_=self.prompts(image,current,embeddings,self.resize,use_point=True,use_box=True,use_mask=True,
                add_neg=True,margin=0.,gamma=gamma,strength=strength)
            if any(not torch.isfinite(inputs[k]).all() for k in ['point_coords','boxes','mask_inputs']):raise ValueError('Nonfinite official prompt')
            output=self.model.forward_with_image_embeddings(embeddings,[inputs],multimask_output=True)[0]
            best=int(output['iou_predictions'][0].argmax())
            logits=output['masks'][0,best]
            current=(logits[None]>0).to(torch.uint8)
            if iteration in iterations:
                z=logits.float().cpu().numpy();p=probability_from_logits(z)
                result[iteration]=dict(mask=z>0,probability=p,candidate=best,
                    predicted_iou=output['iou_predictions'][0].float().cpu().tolist())
        return result
