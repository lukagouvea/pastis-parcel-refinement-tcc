"""Wait for a frozen pilot and require a real GPU preflight before new work."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from parcel_hrnet.engine import digest,save_json
from scripts.run_temporal_median_experiment import run_stages,now


def completed_pilot(root,expected_proof):
    root=Path(root)
    if digest(root/'source_provenance.json')!=expected_proof:raise ValueError('Prerequisite provenance changed')
    status=root/'pipeline_status.json'
    if not status.exists():return False
    state=json.loads(status.read_text())
    if state['status']=='failed':raise RuntimeError(f'Prerequisite pilot failed: {root}')
    if state['status']!='completed':return False
    queue=json.loads((root/'queue.json').read_text())
    signature=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
    if state['stages_sha256']!=signature or len(state['jobs'])!=len(queue):raise ValueError('Prerequisite queue changed')
    if any(job['status']!='completed' or job['name']!=stage['name'] for job,stage in zip(state['jobs'],queue)):
        raise ValueError('Prerequisite jobs are incomplete')
    report=root/'summary.json'
    if not report.exists():return False
    result=json.loads(report.read_text())
    if result['partial']:return False
    if result['test_evaluated'] or len(result['results'])!=len(queue) or any(r['test_evaluated'] for r in result['results']):
        raise ValueError('Invalid validation-only prerequisite report')
    return True


def verify_preflight(root,expected_proof):
    """Check real exported outputs and every active loss/TensorBoard stream."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    if not completed_pilot(root,expected_proof):raise RuntimeError('GPU preflight is incomplete')
    report=json.loads((root/'summary.json').read_text())
    for result in report['results']:
        name=result['candidate_name'];full=result['validation'];candidate=result['loss_candidate']
        coefficients={'bce':candidate.get('bce_weight',1.),'texture':candidate['texture_weight'],'tanimoto':candidate['tanimoto_weight'],
                      **{k:candidate.get(k+'_weight',0.) for k in ('dice','boundary','boundary_dice','edge')}}
        total=sum(weight*full[key] for key,weight in coefficients.items() if weight)
        if abs(total-full['loss'])>1e-5:raise ValueError('Preflight loss weights mismatch')
        active=['loss','bce','texture']+[key for key in ('tanimoto','dice','boundary','boundary_dice','edge') if key in full]
        for key in active:
            if not math.isfinite(full[key]):raise ValueError('Nonfinite GPU preflight loss')
        for stream in ('train_batches','val_subset','val_full'):
            events=EventAccumulator(str(root/'tensorboard'/name/stream));events.Reload()
            for key in active:
                if 'loss/'+key not in events.Tags()['scalars']:raise ValueError(f'Missing loss logging: {name}/{stream}/{key}')
                if not all(math.isfinite(value.value) for value in events.Scalars('loss/'+key)):raise ValueError('Nonfinite TensorBoard loss')
            if stream!='train_batches' and not events.Tags()['images']:raise ValueError('Missing prediction panels')
        for folder in ('masks','probabilities'):
            if len(list((root/name/'validation_full'/folder).glob('*.npy')))!=result['full_validation_patches']:
                raise ValueError('Missing preflight native outputs')
        if (root/name/'test').exists():raise ValueError('Unexpected preflight test output')


def require_trial_prerequisites(root):
    """Public single-candidate execution must not bypass the queued checks."""
    settings=json.loads((root/'pilot_config.json').read_text())
    proofs=settings.get('prerequisite_provenance',{})
    if not proofs:return
    status=root/'dependency_status.json'
    if not status.exists():raise RuntimeError('Run the pilot queue to complete its prerequisites first')
    state=json.loads(status.read_text())
    if state.get('status')!='completed':raise RuntimeError('Pilot prerequisites have not completed successfully')
    if state.get('prerequisite_provenance')!=proofs:raise ValueError('Prerequisite verification record does not match')
    for key,expected in proofs.items():
        if not completed_pilot(Path(settings[key]),expected):raise RuntimeError('Prerequisite pilot is incomplete')
    if settings.get('gpu_preflight_run') and not state.get('gpu_preflight_verified'):
        raise RuntimeError('GPU preflight has not been verified')


def run_prerequisites(root):
    settings=json.loads((root/'pilot_config.json').read_text())
    proofs=settings.get('prerequisite_provenance',{})
    if not proofs:return
    status=root/'dependency_status.json'
    try:
        if settings.get('after_pilot'):
            previous=Path(settings['after_pilot'])
            print(f'Waiting for prior pilot: {previous}',flush=True)
            while not completed_pilot(previous,proofs['after_pilot']):
                save_json(status,dict(status='waiting',after_pilot=str(previous),updated_at=now()))
                time.sleep(15)
        if settings.get('gpu_preflight_run'):
            preflight=Path(settings['gpu_preflight_run'])
            if digest(preflight/'source_provenance.json')!=proofs['gpu_preflight_run']:raise ValueError('Preflight provenance changed')
            save_json(status,dict(status='gpu_preflight',run=str(preflight),updated_at=now()))
            command=[sys.executable,'-u',str(preflight/'code/scripts/run_segrefiner_texture_pilot.py'),'run','--root',str(preflight)]
            run_stages(root/'prerequisite_execution',[dict(name='gpu_preflight',command=command)])
            verify_preflight(preflight,proofs['gpu_preflight_run'])
        save_json(status,dict(status='completed',updated_at=now(),prerequisite_provenance=proofs,
                  gpu_preflight_verified=bool(settings.get('gpu_preflight_run'))))
    except BaseException as error:
        save_json(status,dict(status='failed',error=repr(error),updated_at=now()))
        raise
