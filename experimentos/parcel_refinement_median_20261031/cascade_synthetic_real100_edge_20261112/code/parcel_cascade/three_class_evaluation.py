"""Three-class GDL evaluation and the established binary parcel protocol."""
import json
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from parcel_hrnet.engine import save_array,save_json,digest
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.training import panel as binary_panel
from .engine import log_metrics as binary_log_metrics

LABELS=('background','crop','margin')


def decode_classes(probability):
    probability=np.asarray(probability)
    if probability.ndim!=3 or probability.shape[0]!=3 or not np.isfinite(probability).all():raise ValueError('Expected three probability maps')
    if (probability<0).any() or (probability>1).any() or not np.allclose(probability.sum(0),1,atol=2e-5):
        raise ValueError('Expected softmax probabilities')
    classes=probability.argmax(0).astype(np.uint8)
    return classes,classes==1


class ClassMetrics:
    def __init__(self):self.matrix=np.zeros((3,3),dtype=np.int64)
    def update(self,prediction,target):
        prediction=np.asarray(prediction);target=np.asarray(target);valid=target!=19
        if prediction.shape!=target.shape or not np.isin(prediction,[0,1,2]).all() or not np.isin(target[valid],[0,1,2]).all():
            raise ValueError('Invalid multiclass evaluation labels')
        self.matrix+=np.bincount((3*target[valid].astype(np.int64)+prediction[valid]).ravel(),minlength=9).reshape(3,3)
    def compute(self):
        tp=self.matrix.diagonal();rows=self.matrix.sum(1);cols=self.matrix.sum(0)
        iou={label:float(tp[i]/(rows[i]+cols[i]-tp[i])) if rows[i]+cols[i]-tp[i] else None for i,label in enumerate(LABELS)}
        dice={label:float(2*tp[i]/(rows[i]+cols[i])) if rows[i]+cols[i] else None for i,label in enumerate(LABELS)}
        available=[v for v in iou.values() if v is not None]
        return dict(confusion_matrix=self.matrix.tolist(),iou=iou,dice=dice,mean_iou=float(np.mean(available)) if available else None)


def panel(sample,classes,probability):
    binary_sample={**sample,'target':sample['target']==1}
    top=binary_panel(binary_sample,classes==1,probability[1]).transpose(1,2,0)
    target=sample['encoded_target'];valid=sample['valid_mask'].numpy();h,w=target.shape
    palette=np.zeros((20,3),dtype=np.uint8);palette[1]=[0,200,70];palette[2]=[255,150,0];palette[19]=128
    parts=[palette[target],palette[sample['coarse_classes']].copy(),palette[classes].copy()]
    for channel in range(3):
        p=probability[channel];parts.append(np.stack((p*255,p*180,(1-p)*255),-1).astype(np.uint8))
    image=Image.new('RGB',(6*w,2*(h+24)),(24,24,24));image.paste(Image.fromarray(top),(0,0));draw=ImageDraw.Draw(image)
    for i,(label,part) in enumerate(zip(('GT 3','HRNet 3','CascadePSP 3','P(background)','P(crop)','P(margin)'),parts)):
        part[~valid]=128;image.paste(Image.fromarray(part),(i*w,h+48));draw.text((i*w+3,h+29),label,fill='white')
    return np.asarray(image).transpose(2,0,1).copy()


def log_metrics(writer,metrics,epoch):
    binary_log_metrics(writer,metrics,epoch)
    for kind,values in metrics['multiclass'].items():
        for metric in ('iou','dice'):
            for name,value in values[metric].items():
                if value is not None:writer.add_scalar(f'multiclass/{kind}/{metric}_{name}',value,epoch)
        if values['mean_iou'] is not None:writer.add_scalar(f'multiclass/{kind}/mean_iou',values['mean_iou'],epoch)
        writer.add_text(f'multiclass/{kind}/confusion_matrix',json.dumps(values['confusion_matrix']),epoch)
    writer.flush()


@torch.inference_mode()
def evaluate(model,dataset,criterion,c,writer=None,epoch=0,output=None):
    model.eval();device=next(model.parameters()).device;meter=PairedMetrics(c['boundary_tolerance_pixels'])
    class_meters={k:ClassMetrics() for k in ('coarse','refined')};sums={};count=0;empty=0;start=time.monotonic()
    visuals=set(np.random.default_rng(c['seed']).permutation(dataset.patch_ids)[:c['tensorboard_images']].tolist())
    for i in range(len(dataset)):
        sample=dataset.native(i);pid=sample['metadata']['patch_id']
        image=sample['model_image'][None].to(device);coarse=sample['coarse_input'][None].to(device)
        target=sample['target'][None].to(device);valid=sample['valid_mask'][None].to(device)
        with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(image,coarse)
        loss,parts=criterion(outputs,target,valid)
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite multiclass validation loss {pid}')
        probability=outputs['out_224'][0].float().softmax(0).cpu().numpy();classes,binary=decode_classes(probability)
        meter.update(sample['coarse_mask'].numpy(),binary,sample['encoded_target'],sample['coarse_probability'],probability[1])
        class_meters['coarse'].update(sample['coarse_classes'],sample['encoded_target']);class_meters['refined'].update(classes,sample['encoded_target'])
        empty+=int(not sample['coarse_mask'].any())
        if parts['valid_pixels']:
            count+=1
            for name,value in parts.items():
                if name!='valid_pixels':sums[name]=sums.get(name,0.)+value
        if writer and pid in visuals:writer.add_image(f'predictions/patch_{pid}',panel(sample,classes,probability),epoch)
        if output is not None:
            paths={name:output/name/f'{pid}.npy' for name in ('classes','probabilities','masks','crop_probabilities')}
            for name,value in (('classes',classes),('probabilities',probability),('masks',binary.astype(np.uint8)),('crop_probabilities',probability[1])):save_array(paths[name],value)
            save_json(output/'metadata'/f'{pid}.json',dict(**sample['metadata'],input_mode=dataset.mode,epoch=epoch,
                class_order=list(LABELS),void_ignored=True,margin_to_background_only_for_binary_metrics=True,
                binary_rule='argmax(softmax3)==1',files_sha256={name:digest(path) for name,path in paths.items()}))
        if (i+1)%64==0 or i+1==len(dataset):print(f'eval3 epoch={epoch} patch={i+1}/{len(dataset)} seconds={time.monotonic()-start:.1f}',flush=True)
    if not count:raise ValueError('No valid evaluation pixels')
    result=meter.compute();result.update(multiclass={k:v.compute() for k,v in class_meters.items()},
        loss_components={k:v/count for k,v in sums.items()},patches=len(dataset),seconds=time.monotonic()-start,empty_coarses_processed=empty)
    if output is not None:save_json(output/'metrics.json',result)
    if writer:log_metrics(writer,result,epoch)
    return result
