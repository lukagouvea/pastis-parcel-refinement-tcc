import numpy as np
from scipy import ndimage
from parcel_hrnet.metrics import BinaryMetrics
from parcel_hrnet.size_metrics import ap_ar_by_size,SCALES


class PairedMetrics:
    def __init__(self,tolerance=2):
        self.meters={s:BinaryMetrics() for s in ('coarse','refined')}
        self.boundary={s:[0,0] for s in self.meters}
        self.sizes={s:{scale:dict(ap50=0.,ar50=0.,patches=0) for scale in SCALES} for s in self.meters}
        self.tolerance=tolerance

    def update(self,coarse,refined,target,coarse_probability,refined_probability):
        target=np.asarray(target);valid=target!=19
        for name,prediction,prob in [('coarse',coarse,coarse_probability),('refined',refined,refined_probability)]:
            self.meters[name].update(prediction,target,prob)
            pred=(np.asarray(prediction)==1)&valid;truth=(target==1)&valid
            def band(mask):
                boundary=mask&~ndimage.binary_erosion(mask,structure=np.ones((3,3)))
                boundary&=valid
                return ndimage.binary_dilation(boundary,structure=np.ones((3,3)),iterations=max(self.tolerance,1))&valid
            a,b=band(pred),band(truth)
            self.boundary[name][0]+=int((a&b).sum());self.boundary[name][1]+=int((a|b).sum())
            for scale,values in ap_ar_by_size(prediction,target,prob).items():
                if values['evaluable']:
                    self.sizes[name][scale]['patches']+=1
                    for key in ('ap50','ar50'):self.sizes[name][scale][key]+=values[key]

    def compute(self):
        result={}
        for name,meter in self.meters.items():
            result[name]=meter.compute()
            intersection,union=self.boundary[name]
            result[name]['boundary_iou']=intersection/max(union,1)
            result[name]['by_size']={scale:{key:values[key]/max(values['patches'],1) for key in ('ap50','ar50')} for scale,values in self.sizes[name].items()}
        result['gains']={key:result['refined'][key]-result['coarse'][key] if result['refined'][key] is not None else None for key in ('iou','recall','precision','ap','ar','boundary_iou')}
        result['gains']['gtc_reduction']=result['coarse']['gtc']-result['refined']['gtc'] if result['refined']['gtc'] is not None else None
        return result
