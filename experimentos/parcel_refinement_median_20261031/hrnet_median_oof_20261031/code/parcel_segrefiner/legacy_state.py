"""Atomic run artifacts and epoch-boundary random state recovery."""
import csv,json,os,random
from pathlib import Path
import numpy as np
import torch


def save_json(path,value):
    path=Path(path);tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');os.replace(tmp,path)


def save_torch(path,value):
    path=Path(path);tmp=path.with_name('.'+path.name+'.tmp')
    try:
        torch.save(value,tmp);os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def save_csv(path,rows):
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def capture_rng(generator):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],loader=generator.get_state())


def restore_rng(state,generator):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    generator.set_state(state['loader'].cpu())
    if state['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
