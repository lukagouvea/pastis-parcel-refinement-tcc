#!/usr/bin/env python3
"""Resume a prepared, frozen SAMRefiner IoU LoRA experiment."""
import argparse
from pathlib import Path
import runpy

if __name__ == '__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root',type=Path,required=True)
    args,_=parser.parse_known_args()
    script=args.root/'code/run_samrefiner_lora.py'
    if not script.is_file():
        raise SystemExit('Prepared frozen campaign required: '+str(script))
    runpy.run_path(str(script),run_name='__main__')
