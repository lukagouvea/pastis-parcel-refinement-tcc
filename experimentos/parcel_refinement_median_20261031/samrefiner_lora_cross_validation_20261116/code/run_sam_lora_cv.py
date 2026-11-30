"""Sequential frozen five-split controller; reuse split1 read-only."""
import csv,json,hashlib,statistics,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
REFERENCE=BASE/'samrefiner_iou_lora_123_4_5_20261116'
CASES=['coarse_rank','gt_rank'];PRODUCERS=['hrnet','unet2d','neurofuser_cnn'];METRICS=['iou','boundary_iou','precision','recall','ap','ar']
FOLDS={1:([1,2,3],4,5),2:([2,3,4],5,1),3:([3,4,5],1,2),4:([4,5,1],2,3),5:([5,1,2],3,4)}
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);temp=Path(str(p)+'.tmp');temp.write_text(json.dumps(v,indent=2)+'\n');temp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seal(run):
    proof=read(run/'completion.json')
    if proof['source_sha256']!=sha(run/'source_provenance.json'):raise ValueError('Changed source identity '+str(run))
    for rel,h in proof['files'].items():
        if sha(run/rel)!=h:raise ValueError('Changed sealed file '+str(run/rel))
def verify_case(run,split):
    seal(run);s=read(run/'summary.json');train,val,test=FOLDS[split]
    if s['status']!='completed' or s['split_id']!=split or s['train_folds']!=train or s['val_fold']!=val or s['test_fold']!=test or s['neurofuser_seen_during_training']:
        raise ValueError('Wrong split or transfer protocol')
    ids=None
    for case in CASES:
        for p in PRODUCERS:
            dest=run/f'test/{case}/{p}';t=read(dest/'summary.json');proof=read(dest/'completion.json')
            if proof['source_sha256']!=sha(run/'source_provenance.json'):raise ValueError('Wrong test source')
            for rel,h in proof['files'].items():
                if sha(dest/rel)!=h:raise ValueError('Changed test output')
            if t!=s['variants'][case]['tests'][p] or t['evaluation_fold']!=test:raise ValueError('Test mismatch')
            rows=read(dest/'evaluation/per_patch.json');current={r['patch_id'] for r in rows}
            if len(current)!=len(rows) or len(rows)!=t['patches'] or {r['fold'] for r in rows}!={test}:raise ValueError('Repeated/wrong-fold patches')
            if ids is None:ids=current
            if current!=ids:raise ValueError('Different test coverage')
    return s,ids
def run():
    files={str(p):sha(p) for p in (ROOT/'code').glob('*') if p.is_file()}
    files.update({str(REFERENCE/f):sha(REFERENCE/f) for f in ['completion.json','source_provenance.json','summary.json']})
    proof_path=ROOT/'source_provenance.json'
    if proof_path.exists():
        if read(proof_path)['files']!=files:raise ValueError('Parent source changed')
    else:save(proof_path,dict(files=files,reused_split=1))
    roots={1:REFERENCE,**{s:ROOT/f'splits/split_{s}' for s in range(2,6)}}
    config=dict(cases={str(k):str(v) for k,v in roots.items()},reused_split=1,producers=PRODUCERS,variants=CASES,
        selection='Independent HRNet/U-Net2D validation per split; NeuroFuser transfer only',summary_averaging='5-fold unweighted mean/sampleSD ddof1; paired fold differences',independent_outer_test=False)
    if (ROOT/'config.json').exists():assert read(ROOT/'config.json')==config
    else:save(ROOT/'config.json',config)
    cases={};seen=set();began=time.monotonic()
    for split in range(1,6):
        child=roots[split]
        if not (child/'completion.json').exists():
            save(ROOT/'status.json',dict(status='running',split=split,completed_splits=list(cases),elapsed_seconds=time.monotonic()-began))
            command=[sys.executable,'-u',str(ROOT/'code/run_samrefiner_lora_split.py'),'--root',str(child),'--split',str(split)]
            for prior in range(1,split):command+=['--reuse-root',str(roots[prior])]
            log=ROOT/f'logs/split_{split}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
        result,ids=verify_case(child,split)
        if seen&ids:raise ValueError('Repeated test patch across folds')
        seen|=ids;cases[str(split)]=dict(root=str(child),result=result,patches=len(ids))
        save(ROOT/'progress.json',dict(completed_splits=list(cases),unique_test_patches=len(seen),elapsed_seconds=time.monotonic()-began))
        print('SPLIT_COMPLETED',split,'unique_patches',len(seen),flush=True)
    assert len(seen)==2433
    aggregate={};rows=[]
    for case in CASES:
        aggregate[case]={}
        for p in PRODUCERS:
            a={side:{} for side in ['coarse','sam_baseline','refined','paired_gains','gains_vs_sam']}
            for k in METRICS:
                before=[cases[str(s)]['result']['variants'][case]['tests'][p]['metrics']['coarse'][k] for s in range(1,6)]
                baseline=[cases[str(s)]['result']['variants'][case]['tests'][p]['baseline_sam_metrics']['refined'][k] for s in range(1,6)]
                after=[cases[str(s)]['result']['variants'][case]['tests'][p]['metrics']['refined'][k] for s in range(1,6)]
                for side,values in [('coarse',before),('sam_baseline',baseline),('refined',after),('paired_gains',[b-a for a,b in zip(before,after)]),('gains_vs_sam',[b-a for a,b in zip(baseline,after)])]:
                    a[side][k]=dict(mean=statistics.mean(values),std=statistics.stdev(values))
                for split,(b,z,v) in enumerate(zip(before,baseline,after),1):rows.append(dict(variant=case,producer=p,split=split,test_fold=FOLDS[split][2],metric=k,coarse=b,sam_baseline=z,lora=v,gain_vs_coarse_pp=(v-b)*100,gain_vs_sam_pp=(v-z)*100))
            aggregate[case][p]=a
    for p,h in files.items():assert sha(p)==h
    save(ROOT/'summary.json',dict(status='completed',patches=2433,folds=cases,aggregate=aggregate,independent_outer_test=False,neurofuser_seen_during_training=False))
    with (ROOT/'metrics_per_fold.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    save(ROOT/'completion.json',dict(source_sha256=sha(proof_path),files={name:sha(ROOT/name) for name in ['summary.json','config.json','metrics_per_fold.csv']}))
    save(ROOT/'status.json',dict(status='completed',completed_splits=[1,2,3,4,5],unique_test_patches=2433,elapsed_seconds=time.monotonic()-began))
    print('CV_COMPLETED',flush=True)
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (ROOT/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except BaseException as e:save(ROOT/'status.json',dict(status='failed',error=str(e),traceback=traceback.format_exc()));raise
