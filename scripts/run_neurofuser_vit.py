#!/usr/bin/env python3
"""Single native ViT producer123/4/5 and the same fixed Cascade as the CNN."""
import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from parcel_neurofixer.campaign import prepare,pipeline,read
from parcel_hrnet.engine import save_json
from scripts.run_hrnet import now


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','run']);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.baseline is None:parser.error('--baseline required')
        prepare(root,ROOT,args.baseline,model='neurofuser_basic_vit');return
    frozen=root/'code/scripts/run_neurofuser_vit.py'
    if Path(__file__).resolve()!=frozen:os.execv(sys.executable,[sys.executable,'-u',str(frozen),'run','--root',str(root)])
    try:pipeline(root,read(root/'config.json'))
    except Exception:
        save_json(root/'status.json',dict(phase='failed',updated_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
