import json
import sys
from pathlib import Path
from parcel_hrnet.engine import digest,save_json


def score(metrics):
    return .5*(metrics['refined']['iou']+metrics['refined']['boundary_iou'])


def select_winners(rows,scope):
    if scope not in ('overall','per_input') or not rows:raise ValueError('A defined validation-only selection scope is required')
    def key(row):
        m=row['validation']['refined']
        return (-score(row['validation']),-m['iou'],-m['ap'],row['name'])
    if scope=='overall':return [sorted(rows,key=key)[0]]
    return [sorted([r for r in rows if r['input']==mode],key=key)[0] for mode in sorted({r['input'] for r in rows})]


def candidates(settings):
    return [dict(name=f'{mode}_{loss}',input=mode,loss=loss) for mode in settings['inputs'] for loss in settings['losses']]


def select_campaign(root):
    settings=json.loads((root/'config.json').read_text());rows=[];proof={}
    for candidate in candidates(settings):
        path=root/'trials'/candidate['name']/'summary.json'
        row=json.loads(path.read_text())
        if any(row[k]!=v for k,v in candidate.items()) or row['test_evaluated'] or row['full_training'] or row['completed_epoch']!=settings['pilot_epochs']:
            raise ValueError('Invalid pilot result')
        if row['validation']['patches']!=len(json.loads((root/'split_manifest.json').read_text())['val_full']):raise ValueError('Incomparable validation cohort')
        if digest(path.parent/'best_model.pth')!=row['checkpoint_sha256']:raise ValueError('Pilot checkpoint changed')
        rows.append(row);proof[str(path.relative_to(root))]=digest(path)
    chosen=select_winners(rows,settings['selection_scope'])
    selection=dict(winners=[{k:row[k] for k in ('name','input','loss')} for row in chosen],
                   criterion='0.5*(validation IoU + validation Boundary IoU); ties IoU, AP, name',
                   trial_summaries_sha256=proof,test_evaluated=False)
    save_json(root/'selection.json',selection);save_json(root/'pilot_results.json',dict(results=rows,test_evaluated=False))
    lines=['# CascadePSP — triagem de losses','','Validação completa; nenhum teste usado na seleção.','',
           '| Entrada | Loss | Época selecionada | IoU (%) | Boundary IoU (%) | AP50 (%) | AR50 (%) |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in sorted(rows,key=lambda r:(r['input'],-score(r['validation']))):
        m=row['validation']['refined'];lines.append(f'| {row["input"]} | {row["loss"]} | {row["best_epoch"]} | '+' | '.join(f'{100*m[k]:.3f}' for k in ('iou','boundary_iou','ap','ar'))+' |')
    lines+=['','Selecionados para treinamento completo: '+', '.join(r['name'] for r in chosen)+'.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    return selection


def selected_candidate(root,mode):
    selection=json.loads((root/'selection.json').read_text())
    rows=[]
    for relative,expected in selection['trial_summaries_sha256'].items():
        if digest(root/relative)!=expected:raise ValueError('Selection source changed')
        rows.append(json.loads((root/relative).read_text()))
    settings=json.loads((root/'config.json').read_text())
    expected=[{key:row[key] for key in ('name','input','loss')} for row in select_winners(rows,settings['selection_scope'])]
    if selection['winners']!=expected:raise ValueError('Selected winners do not match validation ranking')
    winners=[r for r in selection['winners'] if r['input']==mode]
    if len(winners)!=1:raise ValueError('No unique validation-selected winner')
    return winners[0]


def stages(root,settings):
    script=root/'code/scripts/run_cascadepsp_loss_experiment.py'
    def command(mode,*args):return [sys.executable,'-u',str(script),mode,'--root',str(root),*args]
    queue=[dict(name='gpu_preflight',command=command('preflight'))]
    queue += [dict(name='trial_'+c['name'],command=command('trial','--candidate',c['name'])) for c in candidates(settings)]
    queue.append(dict(name='select_by_validation',command=command('select')))
    for mode in settings['inputs']:
        queue.append(dict(name='full_'+mode,command=command('full','--input',mode)))
        queue.append(dict(name='test_'+mode,command=command('test','--input',mode)))
    return queue
