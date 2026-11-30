"""Explicit official PASTIS rotations; old experiments default to split1."""
from parcel_hrnet.data import FOLDS


def fold_spec(split_id=1):
    if type(split_id) is not int or split_id not in FOLDS:
        raise ValueError('Official split_id integer 1–5 required')
    return {key:list(value) for key,value in FOLDS[split_id].items()}
