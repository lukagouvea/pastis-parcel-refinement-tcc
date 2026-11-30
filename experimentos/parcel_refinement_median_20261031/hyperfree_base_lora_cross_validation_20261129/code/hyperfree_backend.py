"""Frozen native HyperFree proposals and the final quality-layer features."""
from pathlib import Path

import numpy as np
import torch

from HyperFree import HyperFree_Predictor
from hyperfree_adapter import WAVELENGTHS, load_hyperfree
from SAMRefiner.sam_refiner import sam_input_prepare


class HyperFreeBackend:
    def __init__(self, checkpoint):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = load_hyperfree(dict(sam_checkpoint=str(checkpoint), sam_model="vit_b"), "cuda")
        self.predictor = HyperFree_Predictor(self.model)
        self.image = torch.zeros((3, 1024, 1024), dtype=torch.uint8, device="cuda")

    @property
    def last(self):
        return self.model.mask_decoder.iou_prediction_head.layers[-1]

    @torch.inference_mode()
    def encode(self, median):
        median = np.asarray(median, dtype=np.float32)
        if median.shape != (10,128,128) or not np.isfinite(median).all() or median.max() <= 0:
            raise ValueError("Invalid ten-band native median")
        self.predictor.reset_image()
        self.predictor.multi_scale_features = []
        self.model.image_encoder.multi_stage_features = []
        self.predictor.set_image(median.transpose(1, 2, 0).copy(), test_mode=True,
                                 spectral_lengths=WAVELENGTHS, GSD=[1.25])
        if set(self.model.image_encoder.last_indices[0]) != set(range(10)):
            raise ValueError("HyperFree encoder omitted a Sentinel-2 band")
        result = self.predictor.features.detach().cpu().numpy().copy()
        self.predictor.multi_scale_features = []
        self.model.image_encoder.multi_stage_features = []
        if result.shape != (1,256,64,64) or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("Invalid HyperFree embeddings")
        return result

    def bind(self, embedding):
        self.predictor.features = torch.as_tensor(embedding, device="cuda")
        self.predictor.original_size = (128,128)
        self.predictor.input_size = (1024,1024)
        self.predictor.is_image_set = True

    @torch.inference_mode()
    def candidates(self, coarse, params, box_only=False, check_native=False):
        captured = {}
        def hook(module, args, output):
            captured["features"] = args[0][0].detach().cpu().numpy().copy()
            captured["scores"] = output[0].detach().cpu().numpy().copy()
        handle = self.last.register_forward_hook(hook)
        try:
            current = torch.as_tensor(np.asarray(coarse, dtype=np.uint8)[None], device="cuda")
            inputs, _ = sam_input_prepare(
                self.image, current, self.predictor.features, self.predictor.transform,
                use_point=not box_only, use_box=True, use_mask=not box_only,
                add_neg=not box_only, margin=0., gamma=params["gamma"], strength=params["strength"])
            logits, scores, low = self.predictor.predict_torch(
                inputs.get("point_coords"), inputs.get("point_labels"), boxes=inputs.get("boxes"),
                mask_input=inputs.get("mask_inputs"), multimask_output=True, return_logits=True)
            masks = logits[0].float().cpu().numpy().copy()
            if masks.shape != (3,128,128) or not np.isfinite(masks).all():
                raise ValueError("Invalid native candidates")
            if not np.array_equal(scores[0].cpu().numpy(), captured["scores"][1:]):
                raise ValueError("HyperFree candidate scores do not align with final layer")
            if check_native:
                bridge = self.model.forward_with_image_embeddings(self.predictor.features, [inputs], multimask_output=True)[0]
                if not all(torch.equal(bridge[k], x) for k, x in
                           zip(("masks", "iou_predictions", "low_res_logits"), (logits, scores, low))):
                    raise ValueError("Native decoder diverges from the verified prompt bridge")
            return {"logits":masks, **captured}
        finally:
            handle.remove()
