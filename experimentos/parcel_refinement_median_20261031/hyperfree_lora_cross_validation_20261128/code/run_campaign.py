"""HyperFree-H SAMRefiner++ quality-head LoRA for the five PASTIS splits."""
import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from hyperfree_backend import HyperFreeBackend
from iou_lora import IoULoRA, candidate_geometry, geometry_score, ranking_loss
from parcel_cascade.preservation import transition_counts
from parcel_hrnet.engine import digest, save_array, save_json
from parcel_hrnet.size_metrics import ap_ar_by_size
from parcel_mixed.data import aggressive_mask
from parcel_segrefiner.metrics import PairedMetrics
from protocol import presentations, split_membership
from sam_backend_reference import probability_from_logits

ROOT = Path(__file__).resolve().parents[1]
PASTIS = Path("/mnt/ssd1tb/pastis")
PARENT = PASTIS / "experiments/parcel_refinement_median_20261031"
SAM = PARENT / "samrefiner_hrnet_unet_cv_20261113"
NEURO = PARENT / "neurofuser_cnn_cross_validation_20261115"
OLD = PARENT / "samrefiner_lora_cross_validation_20261116"
HF = PASTIS / "checkpoints/hyperfree/HyperFree-h.pth"
REAL = ("hrnet","unet2d")
PRODUCERS = (*REAL,"neurofuser_cnn")
CASES = ("coarse_rank","gt_rank")
ENDPOINTS = ("frozen", *CASES)
KEYS = ("iou","boundary_iou","gtc","precision","recall","ap","ar")
BASELINES = dict(hrnet=(71.499,.315),unet2d=(70.665,.483),neurofuser_cnn=(71.130,.262))
SIZES = ("all","small","medium")
METRICS = (*KEYS, *(f"{key}_{size}" for size in SIZES for key in
          ("ap50","ar50","auxiliary_ap50","auxiliary_ar50")))


@lru_cache(maxsize=None)
def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def status(phase, **fields):
    value = dict(phase=phase, updated_at=now(), **fields)
    save_json(ROOT/"status.json",value)
    print(value, flush=True)


def rows(split, part):
    selected = read(SAM/"splits.json")[str(split)][part]
    if not selected or {r["fold"] for r in selected} != set(split_membership(split)[part]):
        raise ValueError(f"Invalid partition for split {split}/{part}")
    return selected


def real_roots():
    return {p:Path(v) for p,v in read(SAM/"config.json")["producers"].items()}


@lru_cache(maxsize=None)
def trusted(path, sha):
    if digest(path)!=sha:
        raise ValueError(f"Input SHA256 mismatch: {path}")
    return path


def image_target(pid):
    root = real_roots()["hrnet"]
    hashes = read(SAM/"cache_provenance.json")["hrnet"]
    image, target = (np.load(trusted(root/rel,hashes[rel]), allow_pickle=False)
                     for rel in (f"inputs/images/{pid}.npy",f"inputs/targets/{pid}.npy"))
    if target.shape!=(128,128) or not np.isin(target,[0,1,2,19]).all():
        raise ValueError(f"Invalid parcel target for {pid}")
    return image, target


def coarse_for(pid, producer, split):
    root = real_roots()[producer] if producer in REAL else NEURO
    if producer in REAL:
        prefix = "coarse/official_out_of_fold"
        hashes = read(SAM/"cache_provenance.json")[producer]
        mask, probability = (np.load(trusted(root/rel,hashes[rel]), allow_pickle=False)
                             for rel in (f"{prefix}/masks/{pid}.npy",f"{prefix}/probabilities/{pid}.npy"))
    else:
        prefix = "coarse/official_out_of_fold"
        meta = read(root/f"{prefix}/metadata/{pid}.json")
        if (meta["producer_fold"] != split or meta["folds"] != split_membership(split)
                or meta["model"] != "neurofuser_basic_cnn"):
            raise ValueError(f"Invalid NeuroFuser test provenance for {pid}")
        mask, probability = (np.load(trusted(root/f"{prefix}/{kind}/{pid}.npy",meta["artifacts_sha256"][kind]), allow_pickle=False)
                             for kind in ("masks","probabilities"))
    return mask.astype(bool), probability[1].astype(np.float32)


def parameters(split):
    selection = read(SAM/"selection.json")["splits"][str(split)]
    if selection["iterations"] != 1:
        raise ValueError("The frozen paired protocol requires one refinement iteration")
    return {key:selection[key] for key in ("strength","gamma","iterations")}


def prepare():
    if (ROOT/"source_provenance.json").exists():
        verify()
        return
    config=dict(
        model="HyperFree-H", bands=10, input_size=1024, native_size=128, encoder_gsd_m=1.25,
        spectral_normalization="historical HyperFree FP32",
        seed=42, rank=4, alpha=1., margin=.02, batch_size=5, max_epochs=20, patience=5,
        learning_rates=[.001,.01,.1], optimizer="SGD", momentum=.9, weight_decay=5e-4,
        real_producers=list(REAL), expected_real_source_probability=dict(hrnet=.5,unet2d=.5),
        mixture=dict(real=.8,synthetic=.2), synthetic_generator="aggressive_compositions_v1",
        mixed_presentations_per_epoch_per_patch=5, synthetic_regenerated_by_epoch=True,
        train_prompts="box only", evaluation_prompts="native SAMRefiner point/box/mask",
        variants=list(CASES), test_only_producer="neurofuser_cnn", void="ignore 19",
        splits={str(i):split_membership(i) for i in range(1,6)},
        prompt_parameters={str(i):parameters(i) for i in range(1,6)},
        selection="epoch 0 eligible; mean geometry across two real validation producers",
        independent_outer_test=False)
    train_ids=set()
    for split in range(1,6):
        for part in ("train","val","test"):
            cohort=rows(split,part)
            if len({r["patch_id"] for r in cohort})!=len(cohort):
                raise ValueError("Duplicate patch within a split")
            if part=="test":
                ids={r["patch_id"] for r in cohort}
                if train_ids & ids:
                    raise ValueError("Duplicate test patch across splits")
                train_ids |= ids
    if len(train_ids)!=2433:
        raise ValueError("The five test folds must cover 2433 unique patches")
    expected=read(HF.parent/"provenance.json")["lfs"]["oid"]
    if digest(HF)!=expected:
        raise ValueError("HyperFree checkpoint does not match published SHA256")
    save_json(ROOT/"config.json",config)
    frozen={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"code").rglob("*.py")}
    frozen.update({name:digest(ROOT/name) for name in ("config.json","launch.sh")})
    refs=(HF,SAM/"config.json",SAM/"selection.json",SAM/"splits.json",SAM/"cache_provenance.json",
          SAM/"source_provenance.json",OLD/"config.json",OLD/"metrics_mean_std.csv",
          NEURO/"coarse/provenance_audit.json")
    save_json(ROOT/"source_provenance.json",dict(frozen=frozen,prior={str(p):digest(p) for p in refs}))
    status("prepared_cpu", training_performed=False)


def verify():
    proof=read(ROOT/"source_provenance.json")
    for path,sha in proof["frozen"].items():
        trusted(ROOT/path,sha)
    for path,sha in proof["prior"].items():
        trusted(Path(path),sha)
    return read(ROOT/"config.json")


def archive(path, **value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f,**value)
    temporary.replace(path)


def decode_training_record(model, coarse, target, params):
    output=model.candidates(coarse,params,box_only=True)
    pred=output["logits"]>0
    _,gt_quality=candidate_geometry(pred,target)
    valid=target!=19
    a=pred & valid
    b=coarse & valid
    union=(a | b).sum((1,2))
    quality=(a & b).sum((1,2))/np.maximum(union,1) if valid.any() else np.full(3,np.nan)
    return {key:output[key] for key in ("features","scores")} | dict(gt_quality=gt_quality,coarse_quality=quality)


def get_archive(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def binding(model,pid,median):
    path=ROOT/f"cache/embedding/{pid}.npy"
    if not path.exists():
        save_array(path,model.encode(median))
    model.bind(np.load(path,allow_pickle=False))


def training_epoch(model,split,epoch,params,seed):
    records=[]
    counts=Counter()
    for row in rows(split,"train"):
        pid=row["patch_id"]
        slots=presentations(pid,epoch,seed)
        cache=ROOT/f"cache/train/{pid}"
        per_source={}
        is_bound=False
        for source in dict.fromkeys(slots):
            key=cache/(f"synthetic_{epoch:02d}.npz" if source=="synthetic" else f"{source}.npz")
            if not key.exists():
                if not is_bound:
                    median,target=image_target(pid)
                    binding(model,pid,median)
                    is_bound=True
                if source=="synthetic":
                    coarse,detail=aggressive_mask(target==1,target!=19,seed,epoch,pid)
                else:
                    coarse,_=coarse_for(pid,source,split)
                data=decode_training_record(model,coarse,target,params)
                archive(key,**data)
            per_source[source]=get_archive(key)
        records.extend(per_source[source] for source in slots)
        counts.update(slots)
    expected=len(rows(split,"train"))
    if counts["synthetic"]!=expected or counts["hrnet"]+counts["unet2d"]!=4*expected:
        raise ValueError("80/20 sampling law violated")
    return stack(records), dict(counts)


def stack(records):
    return {key:np.stack([row[key] for row in records]) for key in records[0]}


def validation_bank(model,split,params):
    folder=ROOT/f"splits/split_{split}"
    path=folder/"validation_features.npz"
    if path.exists():
        return get_archive(path)
    records=[]
    for row in rows(split,"val"):
        pid=row["patch_id"]
        median,target=image_target(pid)
        binding(model,pid,median)
        for producer in REAL:
            coarse,_=coarse_for(pid,producer,split)
            out=model.candidates(coarse,params)
            counts,_=candidate_geometry(out["logits"]>0,target)
            records.append(dict(features=out["features"],scores=out["scores"],counts=counts))
    records=stack(records)
    archive(path,**records)
    return records


def adapted_scores(adapter,features,scores):
    return scores+F.linear(F.linear(features,adapter.A),adapter.B)*(adapter.alpha/adapter.rank)


def selection_score(bank,scores):
    choice=scores[:,1:].argmax(1)
    return float(np.mean([geometry_score(bank["counts"][i::2],choice[i::2]) for i in range(2)]))


def fit(model,split,c,params):
    folder=ROOT/f"splits/split_{split}"
    path=folder/"selection.json"
    if path.exists():
        out=read(path)
        for trial in out["variants"].values():
            trusted(Path(trial["checkpoint"]),trial["checkpoint_sha256"])
        return out
    val=validation_bank(model,split,params)
    vx=torch.from_numpy(val["features"]).float()
    vs=torch.from_numpy(val["scores"]).float()
    frozen=copy.deepcopy(model.last).cpu()
    best0=selection_score(val,val["scores"])
    trials={}
    for case in CASES:
        for lr in c["learning_rates"]:
            torch.manual_seed(c["seed"])
            adapter=IoULoRA(copy.deepcopy(frozen),c["rank"],c["alpha"])
            optim=torch.optim.SGD([adapter.A,adapter.B],lr=lr,momentum=c["momentum"],weight_decay=c["weight_decay"])
            trials[case,lr]=dict(adapter=adapter,optimizer=optim,best=adapter.adapter_state(),
                 epoch=0,score=best0,wait=0,history=[],rng=torch.Generator().manual_seed(c["seed"]))
    for epoch in range(1,c["max_epochs"]+1):
        active=[(key,trial) for key,trial in trials.items() if trial["wait"]<c["patience"]]
        if not active:
            break
        status("training",split=split,epoch=epoch)
        data,counts=training_epoch(model,split,epoch,params,c["seed"])
        x=torch.from_numpy(data["features"]).float()
        scores=torch.from_numpy(data["scores"]).float()
        for (case,lr),t in active:
            y=torch.from_numpy(data["coarse_quality" if case=="coarse_rank" else "gt_quality"]).float()
            eligible=torch.where(torch.isfinite(y).all(1))[0]
            order=eligible[torch.randperm(len(eligible),generator=t["rng"])]
            losses=[]
            for ids in order.split(c["batch_size"]):
                t["optimizer"].zero_grad(set_to_none=True)
                loss=ranking_loss(adapted_scores(t["adapter"],x[ids],scores[ids])[:,1:],y[ids],c["margin"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite LoRA ranking loss")
                loss.backward()
                t["optimizer"].step()
                losses.append(float(loss.detach()))
            with torch.no_grad():
                value=selection_score(val,adapted_scores(t["adapter"],vx,vs).numpy())
            t["history"].append(dict(epoch=epoch,score=value,loss=float(np.mean(losses)),sources=counts))
            if value>t["score"]+1e-12:
                t.update(score=value,epoch=epoch,best=t["adapter"].adapter_state(),wait=0)
            else:
                t["wait"]+=1
            save_json(folder/f"training/{case}/lr_{lr:g}/history.json",t["history"])
    chosen={}
    for case in CASES:
        lr=max(c["learning_rates"],key=lambda lr:(trials[case,lr]["score"],-trials[case,lr]["epoch"],-lr))
        t=trials[case,lr]
        dest=folder/f"training/{case}/best_adapter.pt"
        dest.parent.mkdir(parents=True,exist_ok=True)
        torch.save(t["best"],dest)
        chosen[case]=dict(learning_rate=lr,best_epoch=t["epoch"],score=t["score"],
                          checkpoint=str(dest),checkpoint_sha256=digest(dest))
    result=dict(split=split,validation_fold=split_membership(split)["val"][0],baseline_score=best0,
                test_and_transfer_excluded=True,variants=chosen,sealed_at=now())
    save_json(path,result)
    return result


def smoke(c):
    if not torch.cuda.is_available():
        raise ValueError("CUDA required for HyperFree")
    torch.cuda.reset_peak_memory_stats()
    backend=HyperFreeBackend(HF)
    result=smoke_backend(backend,c)
    save_json(ROOT/"gpu_preflight.json",result)
    status("prepared",training_performed=False,peak_cuda_mib=result["peak_cuda_mib"])


def smoke_backend(backend,c):
    row=rows(1,"train")[0]
    pid=row["patch_id"]
    median,target=image_target(pid)
    embedding=backend.encode(median)
    altered=median.copy()
    altered[8]*=.5
    difference=float(np.max(np.abs(backend.encode(altered)-embedding)))
    if difference<=1e-5:
        raise ValueError("SWIR band does not affect HyperFree embedding")
    backend.bind(embedding)
    params=parameters(1)
    coarse,_=coarse_for(pid,"hrnet",1)
    baseline=backend.candidates(coarse,params,check_native=True)
    synthetic,detail=aggressive_mask(target==1,target!=19,c["seed"],1,pid)
    train=decode_training_record(backend,synthetic,target,params)
    layer=backend.last
    adapter=IoULoRA(copy.deepcopy(layer).cpu(),c["rank"],c["alpha"])
    features=torch.from_numpy(train["features"][None])
    scores=torch.from_numpy(train["scores"][None])
    quality=torch.from_numpy(train["gt_quality"][None]).float()
    loss=ranking_loss(adapted_scores(adapter,features,scores)[:,1:],quality,c["margin"])
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                       for p in (adapter.A,adapter.B)):
        raise ValueError("Invalid adapter backward")
    with torch.no_grad():
        adapter.B.fill_(.1)
    backend.model.mask_decoder.iou_prediction_head.layers[-1]=adapter.cuda()
    try:
        after=backend.candidates(coarse,params)
    finally:
        backend.model.mask_decoder.iou_prediction_head.layers[-1]=layer
    if not np.array_equal(baseline["logits"],after["logits"]) or np.array_equal(baseline["scores"],after["scores"]):
        raise ValueError("IoU adapter altered mask proposals or did not alter ranking scores")
    return dict(status="passed",training_performed=False,optimizer_steps=0,patch_id=pid,synthetic=detail,
                input_channels=10,swir_difference=difference,native_decoder_exact=True,
                candidate_logits_bitwise_unchanged=True,trainable_parameters=sum(p.numel() for p in (adapter.A,adapter.B)),
                backward_loss=float(loss.detach()),gpu=torch.cuda.get_device_name(),
                peak_cuda_mib=round(torch.cuda.max_memory_allocated()/2**20),
                source_sha256=digest(ROOT/"source_provenance.json"))


def csv_write(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    names=list(dict.fromkeys(k for row in records for k in row))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=names)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def per_patch(patch, split, producer, endpoint, coarse, target, source_prob, pred, probability, choice):
    meter=PairedMetrics(2)
    meter.update(coarse,pred,target,source_prob,probability)
    data=meter.compute()
    row=dict(patch_id=patch,split=split,fold=split_membership(split)["test"][0],
             producer=producer,variant=endpoint,candidate=int(choice),**transition_counts(coarse,pred,target))
    for side in ("coarse","refined"):
        row.update({f"{side}_{key}":value for key,value in data[side].items() if key!="by_size"})
        row[f"{side}_boundary_intersection"],row[f"{side}_boundary_union"]=meter.boundary[side]
        for size,stats in data[side]["by_size"].items():
            row.update({f"{side}_{key}_{size}":value for key,value in stats.items()})
    auxiliary=ap_ar_by_size(pred,target,source_prob)
    row.update({f"auxiliary_{key}_{size}":stats[key] for size,stats in auxiliary.items()
                for key in ("ap50","ar50","evaluable")})
    return row


def write_test_result(folder,data,rows):
    for side in ("coarse","refined"):
        for size,stats in data[side]["by_size"].items():
            for key,val in stats.items():
                data[side][f"{key}_{size}"]=val
                aux=f"auxiliary_{key}_{size}"
                values=[r[aux] for r in rows if r[f"auxiliary_evaluable_{size}"]]
                data[side][aux]=float(np.mean(values)) if side=="refined" and values else val
    data["preservation"]={k:sum(r[k] for r in rows) for k in
                          ("changed_valid_pixels","fixed_errors","introduced_errors","net_errors_removed")}
    csv_write(folder/"per_patch.csv",rows)
    files={str(path.relative_to(folder)):digest(path) for path in folder.rglob("*")
           if path.is_file() and path.name not in ("completion.json","summary.json")}
    save_json(folder/"summary.json",data)
    files["summary.json"]=digest(folder/"summary.json")
    save_json(folder/"completion.json",dict(files=files,source_sha256=digest(ROOT/"source_provenance.json")))


def evaluate(model,split,c,params,selection):
    folder=ROOT/f"splits/split_{split}/test"
    if (folder/"completion.json").exists():
        summary=read(folder/"completion.json")
        if summary["selection_sha256"]!=digest(folder.parent/"selection.json"):
            raise ValueError("Test selection changed")
        for relative,sha in summary["manifests"].items():
            proof=read(trusted(folder/relative,sha))
            out=(folder/relative).parent
            for name,value in proof["files"].items():
                trusted(out/name,value)
        return
    if not selection["test_and_transfer_excluded"]:
        raise ValueError("Test/transfer remained sealed before selection")
    layer=copy.deepcopy(model.last).cpu()
    adapters={}
    for case,trial in selection["variants"].items():
        checkpoint=trusted(Path(trial["checkpoint"]),trial["checkpoint_sha256"])
        net=IoULoRA(copy.deepcopy(layer),c["rank"],c["alpha"])
        net.load_adapter(torch.load(checkpoint,map_location="cpu",weights_only=True))
        adapters[case]=net
    for producer in PRODUCERS:
        status("test",split=split,producer=producer)
        meters={endpoint:PairedMetrics(2) for endpoint in ENDPOINTS}
        patches={endpoint:[] for endpoint in ENDPOINTS}
        for i,record in enumerate(rows(split,"test")):
            pid=record["patch_id"]
            median,target=image_target(pid)
            binding(model,pid,median)
            coarse,source_prob=coarse_for(pid,producer,split)
            out=model.candidates(coarse,params)
            scores=out["scores"]
            choices={"frozen":int(scores[1:].argmax())}
            with torch.no_grad():
                features=torch.from_numpy(out["features"][None])
                native=torch.from_numpy(scores[None])
                for case,adapter in adapters.items():
                    choices[case]=int(adapted_scores(adapter,features,native)[0,1:].argmax())
            for endpoint,idx in choices.items():
                logit=out["logits"][idx]
                pred,prob=logit>0,probability_from_logits(logit)
                meters[endpoint].update(coarse,pred,target,source_prob,prob)
                dest=folder/f"{endpoint}/{producer}"
                save_array(dest/f"masks/{pid}.npy",pred.astype(np.uint8))
                save_array(dest/f"probabilities/{pid}.npy",prob)
                patches[endpoint].append(per_patch(pid,split,producer,endpoint,coarse,target,source_prob,pred,prob,idx))
            if (i+1)%50==0:
                print(f"split {split} {producer} test {i+1}/{len(rows(split,'test'))}",flush=True)
        for endpoint in ENDPOINTS:
            data=meters[endpoint].compute()
            write_test_result(folder/f"{endpoint}/{producer}",data,patches[endpoint])
    manifests={str(p.relative_to(folder)):digest(p) for p in folder.glob("*/*/completion.json")}
    if len(manifests)!=len(PRODUCERS)*len(ENDPOINTS):
        raise ValueError("Incomplete sealed test output")
    save_json(folder/"completion.json",dict(manifests=manifests,selection_sha256=digest(folder.parent/"selection.json")))


def summarize():
    folds,stats,patches=[],[],[]
    for split in range(1,6):
        for endpoint in ENDPOINTS:
            for producer in PRODUCERS:
                folder=ROOT/f"splits/split_{split}/test/{endpoint}/{producer}"
                d=read(folder/"summary.json")
                for side in ("coarse","refined"):
                    folds.append(dict(split=split,test_fold=split_membership(split)["test"][0],producer=producer,
                                      variant=endpoint,stage=side,**{key:d[side][key] for key in METRICS},
                                      **{k:v if side=="refined" else 0 for k,v in d["preservation"].items()}))
                with (folder/"per_patch.csv").open(newline="") as stream:
                    patches.extend(csv.DictReader(stream))
    if len(patches)!=2433*len(PRODUCERS)*len(ENDPOINTS):
        raise ValueError("Invalid patch coverage")
    lines=["# HyperFree-H SAMRefiner++ LoRA — cinco folds","",
           "| Produtor | Variante | IoU (%) | Δ coarse (p.p.) | Δ HyperFree congelado (p.p.) |",
           "|---|---|---:|---:|---:|"]
    for producer in PRODUCERS:
        before=np.array([x["iou"] for x in folds if x["producer"]==producer and x["variant"]=="frozen" and x["stage"]=="coarse"])
        if (round(100*before.mean(),3),round(100*before.std(ddof=1),3))!=BASELINES[producer]:
            raise ValueError(f"Coarse parity failed for {producer}")
        for endpoint in ENDPOINTS:
            for key in METRICS:
                def series(variant,field):
                    return np.array([x[key] for x in folds if x["producer"]==producer and x["variant"]==variant and x["stage"]==field])
                initial,after,frozen=series(endpoint,"coarse"),series(endpoint,"refined"),series("frozen","refined")
                for side,values in (("coarse",initial),("refined",after),("gain",after-initial),("gain_vs_frozen",after-frozen)):
                    stats.append(dict(producer=producer,variant=endpoint,metric=key,stage=side,
                                      mean=float(values.mean()),sample_std=float(values.std(ddof=1))))
                if key=="iou":
                    vals=[after,after-initial,after-frozen]
                    line=[f"{100*v.mean():.3f} ± {100*v.std(ddof=1):.3f}" for v in vals]
                    lines.append(f"| {producer} | {endpoint} | {' | '.join(line)} |")
    csv_write(ROOT/"metrics_per_fold.csv",folds)
    csv_write(ROOT/"metrics_mean_std.csv",stats)
    csv_write(ROOT/"metrics_per_patch.csv",patches)
    (ROOT/"results.md").write_text("\n".join(lines)+"\n")
    results=["metrics_per_fold.csv","metrics_mean_std.csv","metrics_per_patch.csv","results.md"]
    save_json(ROOT/"completion.json",dict(status="completed",splits=5,outputs={name:digest(ROOT/name) for name in results},
              completed_at=now()))


def run(c):
    proof=read(ROOT/"gpu_preflight.json")
    if proof["status"]!="passed" or proof["source_sha256"]!=digest(ROOT/"source_provenance.json"):
        raise ValueError("Valid GPU preflight required")
    backend=HyperFreeBackend(HF)
    for split in range(1,6):
        p=c["prompt_parameters"][str(split)]
        selection=fit(backend,split,c,p)
        evaluate(backend,split,c,p,selection)
    summarize()
    status("complete",completed_splits=5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","verify","smoke","run","tests"))
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.mode=="tests":
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_protocol")).wasSuccessful():
            raise SystemExit(1)
        return
    if args.mode=="prepare":
        prepare()
        return
    c=verify()
    if args.mode=="smoke":
        smoke(c)
    elif args.mode=="run":
        try:
            run(c)
        except BaseException as exc:
            status("failed",reason=str(exc))
            raise


if __name__=="__main__":
    main()
