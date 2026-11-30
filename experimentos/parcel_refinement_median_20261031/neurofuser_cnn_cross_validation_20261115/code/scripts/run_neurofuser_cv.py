#!/usr/bin/env python3
"""Complete remaining NeuroFuser CNN folds and generate audited CV reports."""
import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from parcel_neurofixer.cross_validation import prepare_cv,run_cv
from parcel_hrnet.engine import save_json
from scripts.run_hrnet import now


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--reference',type=Path);parser.add_argument('--refiner-cv',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.reference is None or args.refiner_cv is None:parser.error('--reference and --refiner-cv required')
        prepare_cv(root,ROOT,args.reference,args.refiner_cv);return
    frozen=root/'code/scripts/run_neurofuser_cv.py'
    if Path(__file__).resolve()!=frozen:os.execv(sys.executable,[sys.executable,'-u',str(frozen),'run','--root',str(root)])
    try:run_cv(root)
    except Exception:
        save_json(root/'status.json',dict(phase='failed',updated_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
