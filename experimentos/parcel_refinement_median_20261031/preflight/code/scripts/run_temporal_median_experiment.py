#!/usr/bin/env python3
"""Frozen sequential median experiment: HRNet OOF, then SegRefiner fixed split."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_ap_ar_sizes import write_json as save_json,sha256 as digest


def now():return datetime.now(timezone.utc).isoformat()


def run_stages(root,stages):
    root=Path(root);(root/'logs').mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps(stages,sort_keys=True).encode()).hexdigest()
    path=root/'pipeline_status.json'
    with (root/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():
            state=json.loads(path.read_text())
            if state['stages_sha256']!=signature:raise ValueError('Cannot change a prepared stage sequence')
        else:
            state=dict(started_at=now(),stages_sha256=signature,jobs=[dict(name=s['name'],status='queued') for s in stages])
        state.update(status='running',pid=os.getpid(),updated_at=now())
        state.pop('error',None)
        child=None
        previous=signal.getsignal(signal.SIGTERM)
        def interrupted(signum,frame):raise KeyboardInterrupt(f'Received signal {signum}')
        signal.signal(signal.SIGTERM,interrupted)
        try:
            for index,(stage,job) in enumerate(zip(stages,state['jobs']),1):
                if job['status']=='completed':continue
                log=root/'logs'/f'{index:02d}_{stage["name"]}.log'
                job.update(status='running',started_at=now(),log=str(log))
                state.update(current_stage=stage['name'],updated_at=now())
                save_json(path,state)
                print(f'Starting {stage["name"]}',flush=True)
                env={**os.environ,'TF_CPP_MIN_LOG_LEVEL':'3','OMP_NUM_THREADS':'4',**stage.get('environment',{})}
                with log.open('a',buffering=1) as stream:
                    child=subprocess.Popen(stage['command'],stdout=stream,stderr=subprocess.STDOUT,env=env,pass_fds=(lock.fileno(),))
                    code=child.wait()
                    if code:raise RuntimeError(f'Stage {stage["name"]} exited with status {code}')
                    child=None
                job.update(status='completed',completed_at=now())
                save_json(path,state)
            state.update(status='completed',completed_at=now())
        except BaseException as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            state.update(status='failed',error=repr(exc),failed_at=now())
            for job in state['jobs']:
                if job['status']=='running':job['status']='failed'
            raise
        finally:
            save_json(path,state)
            signal.signal(signal.SIGTERM,previous)


def prepare(root,hrnet_config,segrefiner_config):
    root.mkdir(parents=True,exist_ok=True)
    if (root/'pipeline.json').exists():
        verify(root)
        return
    h=json.loads(hrnet_config.read_text());s=json.loads(segrefiner_config.read_text())
    if h.get('temporal_mode')!='median' or s.get('temporal_mode')!='median':raise ValueError('Both models must use median')
    code=root/'code'
    for name in ('parcel_hrnet','parcel_segrefiner','scripts','tests','configs'):
        shutil.copytree(ROOT/name,code/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT.parent/'HRNet/hrnet.py',code/'architecture.py')
    h['architecture_source']=str(code/'architecture.py')
    hrnet=root/'hrnet_median_oof_20261031';segrefiner=root/'segrefiner_median_split123_4_5_20261031'
    s['coarse_run']=str(hrnet)
    save_json(root/'hrnet_config.json',h);save_json(root/'segrefiner_config.json',s)
    runner=code/'scripts'
    python=sys.executable
    stages=[
        dict(name='prepare_hrnet_median',command=[python,'-u',str(runner/'run_hrnet.py'),'prepare','--campaign',str(hrnet),'--config',str(root/'hrnet_config.json')]),
        dict(name='train_hrnet_oof',command=[python,'-u',str(runner/'run_hrnet.py'),'run','--campaign',str(hrnet)]),
        dict(name='hrnet_ap_ar_by_size',command=[python,'-u',str(runner/'evaluate_ap_ar_sizes.py'),'--campaign',str(hrnet)],environment={'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'}),
        dict(name='prepare_segrefiner_median',command=[python,'-u',str(runner/'run_segrefiner_hrnet.py'),'prepare','--run',str(segrefiner),'--config',str(root/'segrefiner_config.json')]),
        dict(name='train_test_segrefiner',command=[python,'-u',str(runner/'run_segrefiner_hrnet.py'),'run','--run',str(segrefiner)])]
    save_json(root/'pipeline.json',dict(created_at=now(),hrnet_campaign=str(hrnet),segrefiner_campaign=str(segrefiner),stages=stages))
    files={str(p.relative_to(root)):digest(p) for p in sorted(code.rglob('*')) if p.is_file()}
    for name in ('pipeline.json','hrnet_config.json','segrefiner_config.json'):files[name]=digest(root/name)
    save_json(root/'pipeline_source_provenance.json',dict(created_at=now(),files=files))
    save_json(root/'pipeline_status.json',dict(status='prepared',created_at=now(),stages_sha256=hashlib.sha256(json.dumps(stages,sort_keys=True).encode()).hexdigest(),jobs=[dict(name=s['name'],status='queued') for s in stages]))
    print('Median experiment frozen; HRNet and SegRefiner queued sequentially',flush=True)


def verify(root):
    proof=json.loads((root/'pipeline_source_provenance.json').read_text())
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError(f'Frozen pipeline changed: {relative}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','verify'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--hrnet-config',type=Path)
    parser.add_argument('--segrefiner-config',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.hrnet_config or not args.segrefiner_config:parser.error('Both configs are required')
        prepare(root,args.hrnet_config,args.segrefiner_config)
    else:
        frozen=root/'code/scripts/run_temporal_median_experiment.py'
        if Path(__file__).resolve()!=frozen.resolve():os.execv(sys.executable,[sys.executable,str(frozen),args.mode,'--root',str(root)])
        verify(root)
        if args.mode=='run':run_stages(root,json.loads((root/'pipeline.json').read_text())['stages'])


if __name__=='__main__':main()
