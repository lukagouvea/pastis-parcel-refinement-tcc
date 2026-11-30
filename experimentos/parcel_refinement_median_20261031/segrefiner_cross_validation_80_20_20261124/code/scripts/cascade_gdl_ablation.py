"""Pure dependency checks and the loss × photometry factorial."""
import hashlib
import json
from pathlib import Path


def verify_manifest_files(root,proof):
    for name,expected in proof['files'].items():
        h=hashlib.sha256()
        with (Path(root)/name).open('rb') as stream:
            for block in iter(lambda:stream.read(2**20),b''):h.update(block)
        if h.hexdigest()!=expected:raise ValueError('Dependency frozen file changed: '+name)


def ablation_candidates(winners):
    if len(winners)!=2 or {w['input'] for w in winners}!={'rgb','10bands'}:
        raise ValueError('One baseline winner per input required')
    rows=[]
    for mode in ('rgb','10bands'):
        loss=next(w['loss'] for w in winners if w['input']==mode)
        if loss=='gdl':raise ValueError('Baseline must differ from the untested GDL')
        for family,value in (('baseline',loss),('gdl','gdl')):
            for photo in (False,True):
                rows.append(dict(name=f'{mode}_{family}_{"photo" if photo else "geometry"}',input=mode,
                                 loss=value,photometric=photo,family=family))
    return rows


def producer_running(source,state,proc_root='/proc'):
    """The queue may finish before its parent writes the final summary."""
    pid=state.get('pid')
    if type(pid) is not int or pid<=0:raise ValueError('Dependency producer PID required')
    try:command=(Path(proc_root)/str(pid)/'cmdline').read_bytes()
    except FileNotFoundError:return False
    return (str(Path(source).resolve()).encode() in command and
            b'run_cascade_loss_reselection.py' in command)


def final_summary_bytes(source,state):
    # Observe the producer's exit BEFORE reading any bytes to be frozen.
    if producer_running(source,state):return None
    path=Path(source)/'summary.json'
    return path.read_bytes() if path.exists() else None


def dependency_ready(state,queue,summary,producer_active=False):
    if state.get('status')=='failed':raise RuntimeError('Current loss screen failed; baseline cannot be resolved')
    signature=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
    if state.get('stages_sha256')!=signature:raise ValueError('Dependency queue changed')
    jobs=state['jobs']
    if len(jobs)!=len(queue) or any(a['name']!=b['name'] for a,b in zip(jobs,queue)):
        raise ValueError('Dependency jobs changed')
    if state.get('status')!='completed' or any(j['status']!='completed' for j in jobs):return False
    if producer_active:return False
    if summary is None or summary.get('partial'):return False
    if summary.get('test_evaluated') is not False:raise ValueError('Baseline must be validation-only')
    return summary.get('completed')==summary.get('expected')==16
