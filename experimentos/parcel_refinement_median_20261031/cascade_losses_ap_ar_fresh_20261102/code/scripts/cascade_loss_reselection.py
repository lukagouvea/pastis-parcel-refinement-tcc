"""Pure planning and ranking for the fixed-budget Cascade AP/AR loss screen."""
import math
import hashlib
import json
from pathlib import Path
from scripts.checkpoint_selection import choose_epoch


def native_staging_root(campaign,candidate):
    identity=hashlib.sha256(str(Path(campaign).resolve()).encode()).hexdigest()[:16]
    return Path('/workspace/pastis-parcel-refinement/performance_staging/cascade_losses_ap_ar_20261102')/identity/candidate


def verified_published_result(path,audit):
    data=Path(path).read_bytes();result=json.loads(data)
    if audit.get('valid') is not True or hashlib.sha256(data).hexdigest()!=audit['result_sha256'] or result['files_sha256']!=audit['files_sha256']:
        raise ValueError('Published result changed; refuse to replace its original audit')
    return result


def ap_ar_score(metrics):
    ap=metrics['refined']['ap'];ar=metrics['refined']['ar']
    if any(not math.isfinite(v) or not 0<=v<=1 for v in (ap,ar)):raise ValueError('Invalid online AP/AR')
    return .5*(ap+ar)


def effective_plan(plan,history):
    if not plan.get('fresh_training'):return plan
    if [r['epoch'] for r in history]!=list(range(plan['max_epochs']+1)):
        raise ValueError('Fresh screen must finish the same epoch budget for all losses')
    return {**plan,'epoch':choose_epoch(history)['epoch']}


def recovery_plan(history,summary):
    selected=choose_epoch(history);epoch=selected['epoch']
    if selected['validation']['patches']!=64 or summary['validation']['patches']!=482:
        raise ValueError('Expected original 64-patch selection and 482-patch confirmation')
    return dict(epoch=epoch,replay_required=epoch!=summary['best_epoch'],
                use_current_model=epoch!=selected.get('best_epoch',epoch))


def selected_state(checkpoint,epoch):
    if checkpoint['epoch']!=epoch:raise ValueError('Current checkpoint is from a different epoch')
    return checkpoint['model']


def validate_result(result,plan):
    if any(result[k]!=plan[k] for k in ('name','input','epoch')) or result['test_evaluated']:
        raise ValueError('Result candidate/epoch mismatch or test used')
    if result['validation']['patches']!=482:raise ValueError('Full confirmation required')
    for key in ('ap','ar'):
        value=result['validation']['refined'][key]
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid confirmation AP/AR')


def rank_losses(results,expected_names):
    names=[r['name'] for r in results]
    if len(set(names))!=len(names) or set(names)!=set(expected_names):raise ValueError('All distinct candidates must finish before selection')
    for row in results:validate_result(row,row)
    if {r['input'] for r in results}!={'rgb','10bands'}:raise ValueError('Both inputs required')
    def key(row):
        m=row['validation']['refined']
        return (-.5*(m['ap']+m['ar']),-m['ap'],-m['ar'],row['name'])
    return [min((r for r in results if r['input']==mode),key=key) for mode in ('rgb','10bands')]
