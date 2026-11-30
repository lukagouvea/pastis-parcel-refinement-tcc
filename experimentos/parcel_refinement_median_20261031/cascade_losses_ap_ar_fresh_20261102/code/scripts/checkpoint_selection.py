"""Validation-only, chronological AP/AR checkpoint selection and replay checks."""
import math
import hashlib
from pathlib import Path


def confirmation_hashes(run):
    result={}
    for name in ('summary.json','validation_full/metrics.json'):
        result[name]=hashlib.sha256((Path(run)/name).read_bytes()).hexdigest()
    return result


def verify_confirmation_hashes(run,proof):
    if confirmation_hashes(run)!=proof:raise ValueError('Full confirmation metrics changed after audit')


def validation_record(row):
    keys=[key for key in ('validation','val_subset') if key in row]
    if len(keys)!=1:raise ValueError('One validation cohort per history row required')
    return row[keys[0]]


def choose_epoch(history,min_delta=1e-4):
    if not history or not math.isfinite(min_delta) or min_delta<0:raise ValueError('Invalid history or min_delta')
    best=None;best_score=-math.inf;previous=-1;cohort=None
    for row in history:
        epoch=row['epoch'];validation=validation_record(row)
        if type(epoch) is not int or epoch!=previous+1:raise ValueError('History must start at zero and be contiguous')
        previous=epoch;patches=validation['patches']
        if patches<=0 or (cohort is not None and patches!=cohort):raise ValueError('Validation cohort changed')
        cohort=patches;metrics=validation['refined'];ap=metrics['ap'];ar=metrics['ar']
        if any(not math.isfinite(v) or not 0<=v<=1 for v in (ap,ar)):raise ValueError('Invalid AP/AR')
        score=.5*(ap+ar)
        if score>best_score+min_delta:best=row;best_score=score
    return best


def confirmed_validation(selected,summary):
    validation=validation_record(selected)
    if validation['patches']==482:return validation
    if summary['best_epoch']!=selected['epoch'] or summary['validation']['patches']!=482:
        raise ValueError('Selected epoch requires its own full validation confirmation')
    return summary['validation']


def _loss_values(values):
    return values.get('loss_components',{key:values[key] for key in
        ('loss','bce','texture','tanimoto','dice','boundary','boundary_dice','edge') if key in values})


def verify_replay(original,replay,target_epoch,tolerance=1e-6):
    expected=[row for row in original if row['epoch']<=target_epoch]
    if [row['epoch'] for row in replay]!=list(range(target_epoch+1)) or len(expected)!=len(replay):
        raise ValueError('Replay did not reproduce the expected epoch range')
    def compare(a,b,label):
        if set(a)!=set(b):raise ValueError('Replay component mismatch: '+label)
        for key in a:
            if not math.isfinite(a[key]) or not math.isfinite(b[key]) or abs(a[key]-b[key])>tolerance:
                raise ValueError(f'Replay diverged at {label}/{key}: {a[key]} vs {b[key]}')
    for old,new in zip(expected,replay):
        a=validation_record(old);b=validation_record(new)
        if a['patches']!=b['patches']:raise ValueError('Replay validation cohort changed')
        keys=('iou','boundary_iou','ap','ar','recall','precision','gtc')
        compare({key:a['refined'][key] for key in keys if key in a['refined']},
                {key:b['refined'][key] for key in keys if key in b['refined']},f'epoch {old["epoch"]}/metrics')
        compare(_loss_values(a),_loss_values(b),f'epoch {old["epoch"]}/validation loss')
        compare(_loss_values(old.get('optimization',{})),_loss_values(new.get('optimization',{})),
                f'epoch {old["epoch"]}/training loss')
