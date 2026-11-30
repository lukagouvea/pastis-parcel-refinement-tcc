#!/usr/bin/env python3
"""Two independent original-error-weighted SegRefiner fine-tunes, LR1e-6/3e-6."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parcel_hrnet.engine import digest,save_json
from parcel_mixed import producer_training as e
from parcel_mixed import producer_campaign as audit


def case_requests(reference):
    return {name:{**reference,'original_error_weight':3.,'learning_rate':lr}
        for name,lr in [('error3_lr1e6',1e-6),('error3_lr3e6',3e-6)]}


def verify(root):
    proof=audit.read(root/'source_provenance.json')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen ablation changed: '+relative)
    for path,sha in proof['cases'].items():
        if digest(path)!=sha:raise ValueError('Prepared child changed')
    return audit.read(root/'config.json')


def prepare(root,reference):
    if (root/'source_provenance.json').exists():verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New ablation destination required')
    audit.verify_campaign(reference);audit.verify_seal(reference,reference)
    old=audit.read(reference/'config.json')
    if old['training'].get('original_error_weight',1.)!=1. or old['training']['learning_rate']!=1e-6:
        raise ValueError('Original unweighted LR1e-6 baseline required')
    requests=case_requests(old['request'])
    root.mkdir(parents=True,exist_ok=True)
    from scripts.run_segrefiner_mixed_producers import prepare as prepare_case
    cases={}
    for name,request in requests.items():
        case=root/'cases'/name
        prepare_case(case,request);cases[name]=str(case)
    configs=[audit.read(Path(case)/'config.json')['training'] for case in cases.values()]
    if configs[0]['warm_start']!=configs[1]['warm_start']:raise ValueError('Both cases must start from same synthetic weights')
    if {k:v for k,v in configs[0].items() if k!='learning_rate'}!={k:v for k,v in configs[1].items() if k!='learning_rate'}:
        raise ValueError('Only LR may differ between weighted cases')
    settings=dict(reference=str(reference),cases=cases,loss_weight=3.,learning_rates=[1e-6,3e-6],cross_validation=False)
    save_json(root/'config.json',settings)
    for name in ['parcel_mixed','parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','scripts','tests','configs']:
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    queue=[dict(name=name,command=[sys.executable,'-u',str(Path(case)/'code/scripts/run_segrefiner_mixed_producers.py'),'run','--root',case]) for name,case in cases.items()]
    queue.append(dict(name='summary',command=[sys.executable,'-u',str(root/'code/scripts/run_segrefiner_error_lr_ablation.py'),'summary','--root',str(root)]))
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    files.update({name:digest(root/name) for name in ['config.json','queue.json']})
    save_json(root/'source_provenance.json',dict(files=files,cases={str(Path(case)/'source_provenance.json'):digest(Path(case)/'source_provenance.json') for case in cases.values()},
        baseline_completion_sha256=digest(reference/'completion.json')))
    verify(root);print('ABLATION PREPARED',settings,flush=True)


def summarize(root):
    settings=verify(root);results={}
    roots={'baseline_unweighted_lr1e6':settings['reference'],**settings['cases']}
    for name,path in roots.items():
        case=Path(path);train=e.verify_training(case);tests={p:e.verify_test(case,p) for p in ['hrnet','unet2d']}
        results[name]=dict(root=path,training=train,tests=tests)
    save_json(root/'summary.json',dict(status='completed',cases=results,cross_validation=False,independent_outer_test=False))
    labels=dict(baseline_unweighted_lr1e6='BCE+Edge original · LR1e-6',error3_lr1e6='Erros peso3 · LR1e-6',error3_lr3e6='Erros peso3 · LR3e-6')
    lines=['# SegRefiner: peso nos erros originais e learning rate','',
        'Um único split: treino1–3, validação4 e teste5. Ambos os novos ajustes reiniciaram do mesmo checkpoint sintético, com otimizadores novos. Edge e protocolo80/20 iguais.','',
        '| Coarse | Experimento | Melhor época | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in ['hrnet','unet2d']:
        original=results['baseline_unweighted_lr1e6']['tests'][p]['metrics']['coarse']
        values=[100*original[k] for k in ['iou','boundary_iou','precision','recall','ap','ar']]
        lines.append(f'| {p} | Antes | — | '+' | '.join(f'{v:.3f}' for v in values)+' |')
        for name,result in results.items():
            values=[100*result['tests'][p]['metrics']['refined'][k] for k in ['iou','boundary_iou','precision','recall','ap','ar']]
            lines.append(f'| {p} | {labels[name]} | {result["training"]["best_epoch"]} | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','AP50 com confiança própria; auxiliar do segmentador registrada no JSON de cada teste. Pesos originais de cada caso selecionados apenas pela validação dos dois produtores. OOF existente reutilizado, com dependências indiretas do teste preservadas.','',
        '| Coarse | Experimento | Corrigidos | Erros novos | Saldo | AP50 com confiança do segmentador (%) |','|---|---|---:|---:|---:|---:|']
    for p in ['hrnet','unet2d']:
        for name,result in results.items():
            test=result['tests'][p];v=test['metrics']['preservation']
            lines.append(f'| {p} | {labels[name]} | {v["fixed_errors"]} | {v["introduced_errors"]} | {v["net_errors_removed"]} | {100*test["auxiliary_ap50_producer"]:.3f} |')
    (root/'README.md').write_text('\n'.join(lines)+'\n');audit.seal_outputs(root,root,extras=['summary.json','README.md'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','verify','run','summary']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--reference',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root,args.reference.resolve());return
    verify(root)
    if args.mode=='verify':return
    if args.mode=='run':
        from scripts.run_hrnet import exclusive_lock
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,audit.read(root/'queue.json'))
    else:summarize(root)


if __name__=='__main__':main()
