"""Build the frozen official semantic U-TAE with a three-class head."""
import inspect
from pathlib import Path
import sys


def build_model(c):
    vendor=Path(__file__).resolve().parent/'vendor';sys.path.insert(0,str(vendor))
    from src.backbones.utae import UTAE
    from src.learning.weight_init import weight_init
    if not Path(inspect.getfile(UTAE)).resolve().is_relative_to(vendor):raise ValueError('UTAE resolved outside frozen vendor')
    architecture=c['architecture']
    if architecture['out_conv'][-1]!=3:raise ValueError('Three parcel classes required')
    model=UTAE(input_dim=10,**architecture);model.apply(weight_init)
    return model
