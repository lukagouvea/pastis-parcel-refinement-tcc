import importlib.util
from pathlib import Path
import unittest
import torch
import numpy as np

PATH=Path(__file__).resolve().parents[1]/'parcel_samrefiner/iou_lora.py'
def module():
    assert PATH.exists(), 'IoU LoRA implementation is missing'
    spec=importlib.util.spec_from_file_location('iou_lora',PATH)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Tests(unittest.TestCase):
    def test_identity_frozen_base_gradients_and_roundtrip(self):
        m=module();torch.manual_seed(1);base=torch.nn.Linear(8,4);model=m.IoULoRA(base,rank=4,alpha=1)
        x=torch.randn(5,8);expected=base(x).detach().clone()
        assert torch.equal(model(x),expected)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==48
        assert not model.base.weight.requires_grad and not model.base.bias.requires_grad
        loss=m.ranking_loss(model(x)[:,1:],torch.tensor([[.1,.3,.9]]*5));loss.backward()
        assert model.B.grad.abs().sum()>0 and model.base.weight.grad is None
        opt=torch.optim.SGD([model.A,model.B],lr=.1);opt.step()
        assert not torch.equal(model(x),expected)
        copy=m.IoULoRA(torch.nn.Linear(8,4));copy.base.load_state_dict(base.state_dict());copy.load_adapter(model.adapter_state())
        assert torch.equal(copy(x),model(x))

    def test_ranking_improves_correct_candidate_and_ignores_ties(self):
        m=module();scores=torch.tensor([[.9,.2,.1]],requires_grad=True)
        loss=m.ranking_loss(scores,torch.tensor([[.1,.2,.8]]));loss.backward()
        assert scores.grad[0,2]<0 and scores.grad[0,0]>0
        tied=torch.zeros((2,3),requires_grad=True);loss=m.ranking_loss(tied,torch.ones((2,3)));loss.backward()
        assert loss.item()==0 and tied.grad.abs().sum()==0
        with self.assertRaises(ValueError):m.ranking_loss(scores,torch.full_like(scores,float('nan')))

    def test_void_geometry_and_selection_aggregate_counts(self):
        m=module();target=np.array([[1,1,19],[0,0,19],[0,0,19]])
        masks=np.array([[[1,1,0],[0,0,0],[0,0,0]],[[1,0,1],[0,0,1],[0,0,1]],[[1,1,1],[1,1,1],[1,1,1]]],bool)
        counts,ious=m.candidate_geometry(masks,target)
        assert ious.tolist()==[1.,.5,1/3]
        assert counts.shape==(3,4)
        quality=m.candidate_geometry(masks,np.full((3,3),19))[1]
        assert np.isnan(quality).all()
        assert m.geometry_score(counts[None],np.array([0]))==1
        assert m.geometry_score(counts[None],np.array([1]))<1

if __name__=='__main__':unittest.main()
