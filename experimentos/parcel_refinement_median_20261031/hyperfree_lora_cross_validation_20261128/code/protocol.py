from parcel_cascade.folds import fold_spec
from parcel_mixed.producers import producer_for


def split_membership(split):
    return fold_spec(split)


def presentations(patch_id, epoch, seed):
    return tuple(producer_for(seed, epoch, patch_id, slot) for slot in range(4)) + ('synthetic',)
