#!/usr/bin/env python3
"""Train full-series U-TAE on current parcel targets and export5producer OOF."""
import argparse
import gc
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from parcel_utae.campaign import prepare,run,read
from parcel_hrnet.engine import save_json
from scripts.run_hrnet import verify_sources,exclusive_lock,now


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','fold']);p.add_argument('--root',type=Path,required=True);p.add_argument('--split',type=int)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,ROOT);return
    frozen=root/'code/scripts/run_utae_parcel.py'
    if Path(__file__).resolve()!=frozen:os.execv(sys.executable,[sys.executable,'-u',str(frozen),a.mode,'--root',str(root),*(['--split',str(a.split)] if a.split is not None else [])])
    try:
        if a.mode=='run':run(root)
        else:
            from parcel_utae.engine import train_fold,evaluate_fold
            import torch
            c=read(root/'config.json');verify_sources(root)
            if a.split not in c['folds']:raise ValueError('Unrequested split')
            with exclusive_lock(root/f'training/fold_{a.split}/fold.lock'):
                train_fold(root,c,a.split);gc.collect();torch.cuda.empty_cache();evaluate_fold(root,c,a.split)
    except BlockingIOError:raise SystemExit('UTAE controller or split already locked')
    except Exception:
        save_json(root/'status.json',dict(phase='failed',updated_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
