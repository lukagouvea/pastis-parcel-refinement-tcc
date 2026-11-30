"""Five official SegRefiner rotations with sealed split-one parity gates."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent
PARENT = ROOT.parent
SYNTHETIC = PARENT / "segrefiner_agnostic_v2_60_20261107"
MIXED = PARENT / "segrefiner_hrnet_unet_oof80_edge_20261113"
CASCADE = PARENT / "cascade_cross_validation_80_20_20261112"
NEURO = PARENT / "neurofuser_cnn_cross_validation_20261115"
INITIAL = "/workspace/pastis-parcel-refinement/checkpoints/refiners/segrefiner_lr_initial.pth"

from parcel_cascade.folds import fold_spec
from parcel_cascade.preservation import transition_counts
from parcel_hrnet.engine import digest, save_json
from parcel_hrnet.size_metrics import SCALES, ap_ar_by_size
from parcel_mixed import producer_campaign as mixed_audit, producer_training as mixed
from parcel_mixed.campaign import seal_outputs, verify_seal
from parcel_segrefiner import agnostic
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.epoch_logging import prepare_train_monitor
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.model import SegRefinerLR
from scripts.run_segrefiner_agnostic import preflight as preflight_synthetic
from scripts.run_segrefiner_mixed_producers import preflight as preflight_mixed

read = mixed_audit.read
PRODUCERS = ("hrnet", "unet2d", "neurofuser_cnn")
ENDPOINTS = ("pretrain", "selected")
REPORTED = {
    "hrnet": (71.499, .315),
    "unet2d": (70.665, .483),
    "neurofuser_cnn": (71.130, .262),
}
PRIMARY = ("iou", "boundary_iou", "precision", "recall", "gtc", "ap", "ar")
SIZED = tuple(f"{metric}_{scale}" for scale in SCALES for metric in ("ap50", "ar50"))
EDITS = ("changed_valid_pixels", "fixed_errors", "introduced_errors", "net_errors_removed")


def now():
    return datetime.now(timezone.utc).isoformat()


def csv_write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def test_reference(split):
    return MIXED if split == 1 else CASCADE / f"splits/split_{split}/mixed"


def split_manifest(split):
    ref = read(test_reference(split) / "split_manifest.json")
    folds = fold_spec(split)
    for name, paths in ref.items():
        if name not in folds or not paths or any(row["fold"] not in folds[name] for row in paths):
            raise ValueError(f"Unexpected fold in original CV: split {split}, {name}")
    if len({r["patch_id"] for rows in ref.values() for r in rows}) != 2433:
        raise ValueError("Official rotations must partition 2,433 patches")
    return ref


def producers():
    return {**read(MIXED / "config.json")["producers"], "neurofuser_cnn": str(NEURO)}


def dataset(split, producer):
    return SegRefinerDataset(producers()["unet2d"], split_manifest(split)["test"],
                             model_size=256, pad_width=20, temporal_mode="median",
                             image_channels=10, coarse_root=producers()[producer])


def test_hashes():
    paths = {}
    roots = producers()
    for index in range(1, 6):
        ref = test_reference(index)
        rows = split_manifest(index)["test"]
        proof = read(ref / "test_input_provenance.json")["producers"]
        for producer in PRODUCERS:
            for row in rows:
                patch = row["patch_id"]
                suffix = f"{patch}.npy"
                for rel in (f"coarse/official_out_of_fold/masks/{suffix}",
                            f"coarse/official_out_of_fold/classes/{suffix}",
                            f"coarse/official_out_of_fold/probabilities/{suffix}",
                            f"coarse/official_out_of_fold/metadata/{patch}.json"):
                    path = Path(roots[producer]) / rel
                    sha = digest(path)
                    if producer != "neurofuser_cnn" and proof[producer][rel] != sha:
                        raise ValueError(f"Original CV OOF inputs changed: {path}")
                    paths[str(path)] = sha
                if producer == "neurofuser_cnn":
                    meta = read(NEURO / f"coarse/official_out_of_fold/metadata/{patch}.json")
                    if (meta["model"] != "neurofuser_basic_cnn" or meta["producer_fold"] != index
                            or meta["folds"] != fold_spec(index)):
                        raise ValueError(f"Incorrect NeuroFuser OOF provenance: {patch}")
                for kind in ("images", "targets"):
                    rel = f"inputs/{kind}/{suffix}"
                    path = Path(roots["unet2d"]) / rel
                    sha = paths.get(str(path)) or digest(path)
                    if sha != proof["unet2d"][rel]:
                        raise ValueError(f"Original CV image/target has changed: {path}")
                    paths[str(path)] = sha
    return paths


def coarse_gate():
    roots = producers()
    per_split = {}
    for split in range(1, 6):
        rows = split_manifest(split)["test"]
        per_split[str(split)] = {}
        for producer, root in roots.items():
            tp = union = 0
            for row in rows:
                pid = row["patch_id"]
                y = np.load(Path(roots["unet2d"]) / f"inputs/targets/{pid}.npy", allow_pickle=False)
                mask = np.load(Path(root) / f"coarse/official_out_of_fold/masks/{pid}.npy", allow_pickle=False) == 1
                truth = y == 1
                valid = y != 19
                tp += int((mask & truth & valid).sum())
                union += int(((mask | truth) & valid).sum())
            per_split[str(split)][producer] = tp / union
    means = {}
    passed = True
    for producer, expected in REPORTED.items():
        values = np.asarray([row[producer] for row in per_split.values()])
        actual = 100 * values.mean(), 100 * values.std(ddof=1)
        matches = tuple(round(x, 3) for x in actual) == expected
        passed &= matches
        means[producer] = dict(mean=actual[0], sample_std=actual[1], reported=list(expected), matches=matches)
    save_json(ROOT / "coarse_parity.json", dict(passed=passed, per_split=per_split, percent=means))
    if not passed:
        raise ValueError("STOP: coarse baselines differ from the published five-fold results")
    return per_split


def assert_split1(producer, metrics):
    published = {
        "hrnet": {"iou": 72.100, "boundary_iou": 73.492, "precision": 81.768,
                  "recall": 85.910, "ap": 34.218, "ar": 45.919},
        "unet2d": {"iou": 71.378, "boundary_iou": 72.977, "precision": 80.875,
                   "recall": 85.874, "ap": 31.352, "ar": 42.159},
    }
    actual = {key: round(100 * metrics["refined"][key], 3) for key in published[producer]}
    if actual != published[producer]:
        save_json(ROOT / "split1_parity_failure.json", dict(producer=producer, actual=actual, expected=published[producer]))
        raise ValueError(f"STOP: split-one replay differs from README: {producer}, {actual}")
    return actual


def coarse_and_archive_checks():
    coarse_gate()
    outputs = {}
    for producer in PRODUCERS[:2]:
        data, meter = dataset(1, producer), PairedMetrics(2)
        old = MIXED / f"test/{producer}/evaluation"
        for index, pid in enumerate(data.patch_ids):
            sample = data.native(index)
            mask = np.load(old / f"masks/{pid}.npy", allow_pickle=False)
            probability = np.load(old / f"probabilities/{pid}.npy", allow_pickle=False)
            if not np.array_equal(mask, probability >= .5):
                raise ValueError("Archived SegRefiner mask and confidence disagree")
            meter.update(sample["coarse_mask"].numpy(), mask, sample["encoded_target"],
                         sample["coarse_probability"], probability)
        outputs[producer] = assert_split1(producer, meter.compute())
    save_json(ROOT / "split1_archive_parity.json", dict(passed=True, results=outputs))


def freeze():
    if (ROOT / "source_provenance.json").exists():
        verify()
        return
    old = agnostic.verify_case(SYNTHETIC, "long_60")
    adjusted = mixed.verify_training(MIXED)
    for producer in PRODUCERS[:2]:
        mixed.verify_test(MIXED, producer)
    if (old["completed_epoch"] != 60 or old["best_epoch"] != 18 or adjusted["best_epoch"] != 0
            or old["best_checkpoint_sha256"] != adjusted["warm_start_sha256"]):
        raise ValueError("STOP: split-one checkpoint lineage differs from the recorded protocol")
    coarse_and_archive_checks()
    pinned = [Path(INITIAL), SYNTHETIC / "config.json", SYNTHETIC / "source_provenance.json",
              MIXED / "config.json", MIXED / "source_provenance.json", MIXED / "README.md",
              CASCADE / "source_provenance.json", NEURO / "coarse/provenance_audit.json",
              NEURO / "metrics_per_fold.csv", NEURO / "metrics_mean_std.csv"]
    for item in (SYNTHETIC / "trials/long_60", MIXED / "training"):
        pinned.extend(item / name for name in ("best_model.pth", "history.json", "summary.json", "completion.json"))
    for split in range(1, 6):
        pinned.extend(test_reference(split) / name for name in
                      ("split_manifest.json", "input_provenance.json", "test_input_provenance.json", "oof_provenance.json"))
    for producer in PRODUCERS[:2]:
        pinned.extend(MIXED / f"test/{producer}/{name}" for name in ("completion.json", "summary.json"))
    settings = dict(splits={str(i): fold_spec(i) for i in range(1, 6)}, references=dict(
        synthetic=str(SYNTHETIC), adjusted=str(MIXED), cascade=str(CASCADE), transfer_no_training=str(NEURO)),
        producers=producers(), reused_split=1, new_splits=[2, 3, 4, 5], synthetic_epochs=60,
        mixed_max_epochs=30, mixed_patience=6, independent_outer_test=False, created_at=now())
    save_json(ROOT / "config.json", settings)
    save_json(ROOT / "queue.json", [
        dict(split=split, phases=["reuse", "parity_test"] if split == 1 else
             ["preflight_synthetic", "train_synthetic", "preflight_mixed", "train_mixed", "test"])
        for split in range(1, 6)
    ])
    paths = test_hashes()
    save_json(ROOT / "test_inputs_sha256.json", paths)
    files = {str(path.relative_to(ROOT)): digest(path) for path in CODE.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    for name in ("config.json", "queue.json", "rotation_adaptation.diff", "launch.sh",
                 "coarse_parity.json", "split1_archive_parity.json", "test_inputs_sha256.json"):
        files[name] = digest(ROOT / name)
    save_json(ROOT / "source_provenance.json", dict(files=files, reused_artifacts={str(p):digest(p) for p in pinned}))
    save_json(ROOT / "prepared.json", dict(prepared_at=now(), split1_retrained=False, coarse_parity=True,
                                         archive_parity=True, first_gpu_stage="split_1_native_parity"))
    print("Coarse parity and archived split-one parity passed", flush=True)


def verify():
    proof = read(ROOT / "source_provenance.json")
    for relative, sha in proof["files"].items():
        if digest(ROOT / relative) != sha:
            raise ValueError(f"Frozen CV source changed: {relative}")
    for name, sha in proof["reused_artifacts"].items():
        if digest(name) != sha:
            raise ValueError(f"Reused checkpoint/config changed: {name}")


def paths_for_split(split):
    root = ROOT / f"splits/split_{split}"
    return root / "synthetic", root / "mixed"


def prepare_synthetic(split):
    destination, _ = paths_for_split(split)
    if (destination / "source_provenance.json").is_file():
        agnostic.verify_campaign(destination)
        return destination
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Incomplete synthetic preparation: {destination}")
    template = read(SYNTHETIC / "config.json")
    cfg = dict(template["base_config"], split_id=split, splits=fold_spec(split))
    settings = {**template, "base_config": cfg}
    rows = split_manifest(split)
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "config.json", settings)
    save_json(destination / "split_manifest.json", rows)
    cache = Path(cfg["coarse_run"])
    known = read(test_reference(split) / "input_provenance.json")["producers"]["hrnet"]
    input_paths = [f'inputs/{kind}/{row["patch_id"]}.npy'
                   for key in ("train", "val") for row in rows[key] for kind in ("images", "targets")]
    proof = {path: digest(cache / path) for path in input_paths}
    if any(known[path] != value for path, value in proof.items()):
        raise ValueError("Synthetic image/target differs from frozen Cascade CV")
    save_json(destination / "input_provenance.json", dict(files=proof, producer_predictions_accessed=False))
    agnostic.prepare_validation_bank(destination)
    prepare_train_monitor(destination)
    files = {str(path.relative_to(destination)): digest(path)
             for folder in ("validation_bank", "stress_bank", "train_monitor_bank")
             for path in (destination / folder).rglob("*") if path.is_file()}
    files.update({name:digest(destination/name) for name in ("config.json", "split_manifest.json", "input_provenance.json")})
    initial = digest(cfg["initial_checkpoint"])
    if initial != template["initial_checkpoint_sha256"]:
        raise ValueError("Synthetic initialization differs from split 1")
    save_json(destination / "source_provenance.json", dict(files=files, initial_checkpoint_sha256=initial,
              cached_image_manifest_sha256=digest(cache / "inputs/manifest.json"),
              parent_cv_sha256=digest(ROOT / "source_provenance.json")))
    agnostic.verify_campaign(destination)
    return destination


def prepare_mixed(split, source, synthetic_result):
    _, destination = paths_for_split(split)
    if (destination / "source_provenance.json").is_file():
        mixed_audit.verify_campaign(destination)
        return destination
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Incomplete mixed preparation: {destination}")
    template = read(MIXED / "config.json")
    run = source / "trials/long_60"
    warm = run / "best_model.pth"
    if digest(warm) != synthetic_result["best_checkpoint_sha256"]:
        raise ValueError("Warm start does not match selected synthetic checkpoint")
    c = dict(template["training"], split_id=split, splits=fold_spec(split), warm_start=str(warm),
             selection_source=f"mean_geometry_both_producers_fold{fold_spec(split)['val'][0]}")
    request = dict(template["request"], synthetic_source=str(source))
    settings = dict(template, training=c, request=request)
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "config.json", settings)
    ref = test_reference(split)
    docs = ("split_manifest.json", "input_provenance.json", "test_input_provenance.json", "oof_provenance.json")
    for filename in docs:
        (destination / filename).write_bytes((ref / filename).read_bytes())
    if read(destination / "split_manifest.json") != read(source / "split_manifest.json"):
        raise ValueError("Warm start from wrong split")
    files = {name:digest(destination/name) for name in ("config.json", *docs)}
    save_json(destination / "source_provenance.json", dict(files=files, initial_sha256=digest(INITIAL),
              warm_sha256=digest(warm), initial_and_warm_are_same_split=True,
              synthetic_source_completion_sha256=digest(run / "completion.json"),
              parent_cv_sha256=digest(ROOT / "source_provenance.json")))
    mixed_audit.verify_campaign(destination)
    return destination


def assert_same_state(first, second):
    if digest(first) == digest(second):
        return
    a = torch.load(first, map_location="cpu", weights_only=True)
    b = torch.load(second, map_location="cpu", weights_only=True)
    if a.keys() != b.keys() or not all(torch.equal(value, b[key]) for key, value in a.items()):
        raise ValueError("STOP: epoch-zero checkpoint differs from synthetic pretraining")


def verify_test_inputs(data, producer, locked):
    root = Path(producers()[producer])
    cache = Path(producers()["unet2d"])
    for patch in data.patch_ids:
        paths = [cache / f"inputs/{kind}/{patch}.npy" for kind in ("images", "targets")]
        paths += [root / f"coarse/official_out_of_fold/{kind}/{patch}.{extension}"
                  for kind, extension in (("masks","npy"), ("classes","npy"), ("probabilities","npy"), ("metadata","json"))]
        for path in paths:
            if digest(path) != locked[str(path)]:
                raise ValueError(f"Test input changed after launch: {path}")


def test_patch_rows(directory, data, split, producer, endpoint, sha, metrics):
    rows = []
    for i, patch in enumerate(data.patch_ids):
        sample = data.native(i)
        target = sample["encoded_target"]
        coarse = sample["coarse_mask"].numpy()
        confidence = sample["coarse_probability"]
        pred = np.load(directory / "masks" / f"{patch}.npy", allow_pickle=False)
        prob = np.load(directory / "probabilities" / f"{patch}.npy", allow_pickle=False)
        if not np.array_equal(pred, prob >= .5):
            raise ValueError("Test output mask differs from own confidence threshold")
        patch_meter = PairedMetrics(2)
        patch_meter.update(coarse, pred, target, confidence, prob)
        patch_metrics = patch_meter.compute()
        row = dict(patch_id=patch, split=split, fold=fold_spec(split)["test"][0], producer=producer,
                   checkpoint=endpoint, checkpoint_sha256=sha, **transition_counts(coarse, pred, target))
        for side in ("coarse", "refined"):
            row.update({f"{side}_{key}": value for key, value in patch_metrics[side].items() if key != "by_size"})
            row[f"{side}_boundary_intersection"], row[f"{side}_boundary_union"] = patch_meter.boundary[side]
            side_mask, side_prob = (coarse, confidence) if side == "coarse" else (pred, prob)
            for scale, values in ap_ar_by_size(side_mask, target, side_prob).items():
                for key, value in values.items():
                    row[f"{side}_{key}_{scale}"] = value
        for scale, values in ap_ar_by_size(pred, target, confidence).items():
            for key, value in values.items():
                row[f"auxiliary_{key}_{scale}"] = value
        rows.append(row)
    for side in ("coarse", "refined"):
        for scale in SCALES:
            for metric in ("ap50", "ar50"):
                vals = [row[f"{side}_{metric}_{scale}"] for row in rows if row[f"{side}_evaluable_{scale}"]]
                actual = float(np.mean(vals)) if vals else 0.
                if not np.isclose(actual, metrics[side]["by_size"][scale][metric], atol=1e-12, rtol=0):
                    raise ValueError("Per-patch aggregation differs from original parcel evaluator")
    return rows


def native_test(split, producer, endpoint, checkpoint, epoch, locked):
    run = ROOT / f"splits/split_{split}/test/{endpoint}/{producer}"
    checkpoint_sha = digest(checkpoint)
    if (run / "completion.json").is_file():
        verify_seal(run, ROOT)
        result = read(run / "summary.json")
        if result["checkpoint_sha256"] != checkpoint_sha or result["checkpoint_epoch"] != epoch:
            raise ValueError("Prior test used another checkpoint")
        return result
    data = dataset(split, producer)
    verify_test_inputs(data, producer, locked)
    c = dict(read(MIXED / "config.json")["training"], split_id=split, splits=fold_spec(split))
    from parcel_cascade.agnostic import setup
    setup(c)
    model = SegRefinerLR(INITIAL, "cuda", c["model_size"], c["pad_width"], image_channels=10)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    output = run / "evaluation"
    score = mixed.evaluate_backend(model, data, c, epoch=epoch, output=output,
                                   expected_fold=fold_spec(split)["test"][0])
    del model
    torch.cuda.empty_cache()
    initial = read(ROOT / "coarse_parity.json")["per_split"][str(split)][producer]
    if not np.isclose(score["coarse"]["iou"], initial, atol=1e-12, rtol=0):
        raise ValueError("STOP: coarse IoU differs within test")
    if split == 1 and producer in PRODUCERS[:2]:
        assert_split1(producer, score)
    rows = test_patch_rows(output, data, split, producer, endpoint, checkpoint_sha, score)
    auxiliary = {scale: {metric: float(np.mean([
        row[f"auxiliary_{metric}_{scale}"] for row in rows if row[f"auxiliary_evaluable_{scale}"]
    ])) for metric in ("ap50", "ar50")} for scale in SCALES}
    csv_write(run / "per_patch.csv", rows)
    result = dict(split=split, evaluation_fold=fold_spec(split)["test"][0], producer=producer,
                  checkpoint=endpoint, checkpoint_epoch=epoch, checkpoint_sha256=checkpoint_sha,
                  patches=len(rows), patch_ids=data.patch_ids, metrics=score, auxiliary=auxiliary,
                  confidence_scope="own primary, producer auxiliary", transfer=producer == "neurofuser_cnn")
    save_json(run / "summary.json", result)
    seal_outputs(run, ROOT, extras=["summary.json", "per_patch.csv"], folders=["evaluation"])
    return result


def state(phase, **extra):
    save_json(ROOT / "pipeline_status.json", dict(phase=phase, updated_at=now(), **extra))
    print(phase, extra, flush=True)


def run_cv():
    verify()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the frozen SegRefiner protocol")
    locked = read(ROOT / "test_inputs_sha256.json")
    for split in range(1, 6):
        if split == 1:
            source, adjusted = SYNTHETIC, MIXED
            synthetic_result = agnostic.verify_case(source, "long_60")
            mixed_result = mixed.verify_training(adjusted)
        else:
            if not read(ROOT / "split1_native_parity.json")["passed"]:
                raise ValueError("Native split-one parity required")
            state("synthetic_prepare", split=split)
            source = prepare_synthetic(split)
            state("synthetic_preflight", split=split)
            preflight_synthetic(source)
            state("synthetic_train", split=split)
            synthetic_result = agnostic.train_case(source, "long_60")
            agnostic.verify_case(source, "long_60")
            state("mixed_prepare", split=split)
            adjusted = prepare_mixed(split, source, synthetic_result)
            state("mixed_preflight", split=split)
            preflight_mixed(adjusted)
            state("mixed_train", split=split)
            mixed_result = mixed.train(adjusted)
            mixed.verify_training(adjusted)
        synthetic_model = source / "trials/long_60/best_model.pth"
        selected_model = adjusted / "training/best_model.pth"
        identical = mixed_result["best_epoch"] == 0
        if identical:
            assert_same_state(synthetic_model, selected_model)
        selection = dict(split=split, reused=split == 1, pretrain_epoch=synthetic_result["best_epoch"],
                         mixed_epoch=mixed_result["best_epoch"], mixed_completed=mixed_result["completed_epoch"],
                         pretrain_sha256=digest(synthetic_model), selected_sha256=digest(selected_model),
                         selected_is_same_weights_as_pretrain=identical, sealed_before_test=True)
        selection_path = ROOT / f"splits/split_{split}/selection.json"
        if selection_path.is_file():
            if read(selection_path) != selection:
                raise ValueError("Selection changed after opening test")
        else:
            save_json(selection_path, selection)
        split_root = selection_path.parent
        for stage, history in (("synthetic", source / "trials/long_60/history.json"),
                               ("mixed", adjusted / "training/history.json")):
            curve = []
            for row in read(history):
                val = row["validation"]
                entry = {key:row.get(key) for key in ("epoch", "score", "best_epoch", "wait")}
                values = {stage:val} if stage == "synthetic" else val
                for label, metric in values.items():
                    for key in ("iou", "boundary_iou", "gtc", "precision", "recall", "ap", "ar"):
                        entry[f"{label}_{key}"] = metric["refined"][key]
                curve.append(entry)
            csv_write(split_root / f"validation_curve_{stage}.csv", curve)
        endpoints = {"pretrain": (synthetic_model, selection["pretrain_epoch"]),
                     "selected": (selected_model, selection["mixed_epoch"])}
        for producer in PRODUCERS:
            for endpoint, (checkpoint, epoch) in endpoints.items():
                state("test", split=split, producer=producer, endpoint=endpoint)
                native_test(split, producer, endpoint, checkpoint, epoch, locked)
        if split == 1:
            save_json(ROOT / "split1_native_parity.json", dict(passed=True, devices="original CUDA inference protocol",
                      selected_epoch=selection["mixed_epoch"], same_tensor_state=identical,
                      tested_producers=list(PRODUCERS), checkpoints=list(ENDPOINTS)))
    state("summary")
    summarize()
    state("complete", completed_splits=5)


def table_row(result, side):
    m = result["metrics"][side]
    values = {key:m[key] for key in PRIMARY}
    for scale in SCALES:
        for metric in ("ap50", "ar50"):
            values[f"{metric}_{scale}"] = m["by_size"][scale][metric]
            values[f"auxiliary_{metric}_{scale}"] = (result["auxiliary"][scale][metric]
                                                    if side == "refined" else m["by_size"][scale][metric])
    values.update({key:result["metrics"]["preservation"][key] if side == "refined" else 0 for key in EDITS})
    return values


def summarize():
    all_rows, patches, selection, aggregate = [], [], [], {}
    per_fold, per_patch, training = {}, [], []
    for split in range(1, 6):
        base = ROOT / f"splits/split_{split}"
        training.append(read(base / "selection.json"))
        ids = [row["patch_id"] for row in split_manifest(split)["test"]]
        patches.extend(ids)
        per_fold[str(split)] = {}
        for producer in PRODUCERS:
            per_fold[str(split)][producer] = {}
            for endpoint in ENDPOINTS:
                folder = base / f"test/{endpoint}/{producer}"
                verify_seal(folder, ROOT)
                values = read(folder / "summary.json")
                if values["patch_ids"] != ids:
                    raise ValueError("Coverage differs from official test inventory")
                per_fold[str(split)][producer][endpoint] = values
                for side in ("coarse", "refined"):
                    all_rows.append(dict(split=split, test_fold=values["evaluation_fold"], producer=producer,
                                         checkpoint=endpoint, stage=side, **table_row(values, side)))
                with (folder / "per_patch.csv").open(newline="") as data:
                    per_patch.extend(csv.DictReader(data))
    if len(set(patches)) != len(patches) or len(patches) != 2433 or len(per_patch) != 2433 * 6:
        raise ValueError("Incomplete or duplicated five-fold test coverage")
    summary_rows = []
    lines = ["# SegRefiner 10 bandas — validação cruzada 80/20 BCE + Edge", "",
             "Cinco rotações oficiais. Split 1 reaproveitado. NeuroFuser CNN avaliada apenas por transferência.", ""]
    keys = [*PRIMARY, *SIZED, *(f"auxiliary_{key}" for key in SIZED), *EDITS]
    for producer in PRODUCERS:
        aggregate[producer] = {}
        for endpoint in ENDPOINTS:
            lines.extend([f"## {producer} · {endpoint}", "",
                          "| Métrica | Antes, média ± DP | Depois, média ± DP | Ganho pareado |",
                          "|---|---:|---:|---:|"])
            aggregate[producer][endpoint] = {}
            rows = [row for row in all_rows if row["producer"] == producer and row["checkpoint"] == endpoint]
            for metric in keys:
                before, after = (np.array([row[metric] for row in rows if row["stage"] == side])
                                 for side in ("coarse", "refined"))
                scale = 1 if metric in EDITS else 100
                unit = "pixels" if metric in EDITS else "p.p."
                stats = {}
                labels = []
                for side, vector in (("coarse", before), ("refined", after), ("gain", after-before)):
                    mean, sample_std = float(vector.mean()), float(vector.std(ddof=1))
                    stats[side] = dict(mean=mean, sample_std=sample_std)
                    summary_rows.append(dict(producer=producer, checkpoint=endpoint, metric=metric, stage=side,
                                             mean=mean, sample_std=sample_std, folds=5))
                    labels.append(f"{scale * mean:.3f} ± {scale * sample_std:.3f}")
                aggregate[producer][endpoint][metric] = stats
                lines.append(f"| {metric} | {' | '.join(labels)} {unit} |")
            lines.append("")
    lines.extend(["## Checkpoints selecionados", "",
                  "| Split | Pré-treino | Ajuste | Época zero, pesos iguais ao pré-treino |",
                  "|---:|---:|---:|---|"])
    for row in training:
        lines.append(f"| {row['split']} | {row['pretrain_epoch']} | {row['mixed_epoch']} | "
                     f"{'Sim' if row['selected_is_same_weights_as_pretrain'] else 'Não'} |")
    lines.extend(["", "AP50 primária usa confiança do refinador. A auxiliar usa confiança do produtor.",
                  "DP amostral entre folds, com ddof=1. Para GTC, uma diferença negativa indica menor erro.",
                  "As coarses OOF existentes mantêm dependências indiretas entre os folds dos produtores.", ""])
    csv_write(ROOT / "metrics_per_fold.csv", all_rows)
    csv_write(ROOT / "metrics_mean_std.csv", summary_rows)
    csv_write(ROOT / "metrics_per_patch.csv", per_patch)
    csv_write(ROOT / "selected_epochs.csv", training)
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")
    save_json(ROOT / "summary.json", dict(status="completed", folds=per_fold, aggregate=aggregate,
              selected_epochs=training, patch_count=2433, independent_outer_test=False, completed_at=now()))
    names = ("summary.json", "README.md", "metrics_per_fold.csv", "metrics_mean_std.csv",
             "metrics_per_patch.csv", "selected_epochs.csv", "split1_native_parity.json")
    files = {name:digest(ROOT / name) for name in names}
    for pattern in ("split_*/test/*/*/completion.json", "split_*/selection.json",
                    "split_*/validation_curve_*.csv", "split_*/mixed/training/completion.json",
                    "split_*/synthetic/trials/long_60/completion.json"):
        for item in (ROOT / "splits").glob(pattern):
            files[str(item.relative_to(ROOT))] = digest(item)
    save_json(ROOT / "completion.json", dict(completed_at=now(), files=files,
                                             source_provenance_sha256=digest(ROOT / "source_provenance.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "verify", "run"))
    args = parser.parse_args()
    if args.mode == "prepare":
        try:
            freeze()
            for split in range(2, 6):
                print(f"Preparing frozen synthetic banks for split {split}", flush=True)
                source = prepare_synthetic(split)
                c = agnostic.case_config(source, "long_60")
                train = agnostic.training_dataset(source, c)
                val = agnostic.validation_dataset(source)
                if len(train) != 4 * len(split_manifest(split)["train"]) or any(
                    row["fold"] != fold_spec(split)["val"][0] for row in val.rows
                ):
                    raise ValueError("Invalid rotated synthetic data")
                if train.native(0)["metadata"]["geographic_fold"] not in fold_spec(split)["train"]:
                    raise ValueError("Rotated synthetic training used the wrong fold")
            state("prepared", splits=[1,2,3,4,5], cpu_preflight_passed=True)
        except BaseException as exc:
            state("failed", reason=str(exc))
            raise
    elif args.mode == "verify":
        verify()
    else:
        try:
            run_cv()
        except BaseException as exc:
            state("failed", reason=str(exc))
            raise


if __name__ == "__main__":
    main()

