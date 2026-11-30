# SegRefiner inference components

Source: https://github.com/MengyuWang826/SegRefiner
Commit: 53419a2d38ea3da0b6e2be77e5b45e139195a0b3
Authors: Mengyu Wang, Henghui Ding, Jun Hao Liew, Jiajun Liu, Yao Zhao, Yunchao Wei.
License: Apache-2.0 (LICENSE).

`unet.py` copies diffusion_unet_head.py, replacing only the MMDetection
registry and MMCV BaseModule (with torch.nn.Module).
`inference.py` copies p_sample_loop/p_sample from segrefiner_base.py and
mask2bbox/_get_object_input/_do_paste_mask from segrefiner_instance.py.
Class methods become standalone functions bound by the adapter. Their
mathematics, bilinear interpolation, grid_sample and random sampling are unchanged.
Training, detection formatting and metric dependencies are omitted.
