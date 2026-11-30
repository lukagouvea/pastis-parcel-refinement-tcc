"""Bind the paired spectral pilot to a real GPU check of this code and budget."""
import math
from pathlib import Path
from parcel_hrnet.engine import digest


def source_hashes(root):
    root=Path(root)
    return {str(p.relative_to(root)):digest(p)
            for folder in ('parcel_segrefiner','parcel_hrnet','scripts','tests')
            for p in sorted((root/folder).rglob('*.py')) if '__pycache__' not in p.parts}


def tested_config(base,settings):
    return dict(base_config=base,loss_candidates=settings['loss_candidates'],
                epochs_per_candidate=settings['epochs_per_candidate'],validation_subset_size=settings['validation_subset_size'])


def validate_certificate(proof,config,sources):
    if proof.get('status')!='passed' or proof.get('tested_config')!=config or proof.get('source_files')!=sources:
        raise ValueError('GPU preflight code/configuration mismatch or incomplete check')
    for flag in ('full_network_equivalent','native_predictions_equivalent','optimizer_resume_verified'):
        if proof.get(flag) is not True:raise ValueError('GPU preflight failed: '+flag)
    variants=proof.get('variants',{})
    if set(variants)!={'rgb','ten_bands'} or any(v.get('finite') is not True for v in variants.values()):
        raise ValueError('Both inputs require finite GPU optimization')
    spectral=variants['ten_bands'];updates=spectral.get('updates_by_band',[])
    if len(updates)!=7 or any(not math.isfinite(x) or x<=0 for x in updates):
        raise ValueError('Every new spectral band must update')
    if spectral.get('original_buffers_unchanged') is not True:
        raise ValueError('Pretrained RGB/mask input weights changed')
