#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parcel_samrefiner import campaign as c


def main():
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--root',type=Path,required=True);p.add_argument('--reference',type=Path)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':c.prepare(root,ROOT,a.reference.resolve());return
    c.verify(root)
    if a.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    if a.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,c.read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if a.mode.startswith('preflight_'):c.preflight(root,a.mode[len('preflight_'):])
        elif a.mode.startswith('grid_'):c.search(root,a.mode[len('grid_'):])
        elif a.mode=='select':c.select(root)
        elif a.mode.startswith('test_'):c.evaluate(root,int(a.mode[5:]))
        elif a.mode=='summary':c.summarize(root)
        elif a.mode=='visuals':
            from parcel_samrefiner.visuals import generate
            generate(root)
        else:raise ValueError('Unknown stage')


if __name__=='__main__':main()
