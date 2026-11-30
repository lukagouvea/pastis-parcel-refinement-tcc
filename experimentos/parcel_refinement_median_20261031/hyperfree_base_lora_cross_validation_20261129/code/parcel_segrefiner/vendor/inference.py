# Inference functions copied without mathematical changes from official SegRefiner.
import numpy as np
import torch
import torch.nn.functional as F


def p_sample_loop(self, xs, indices, current_device, use_last_step=True):
        res, fine_probs = [], []
        for data in xs:
            x_last, img, cur_fine_probs = data
            if cur_fine_probs is None:
                cur_fine_probs = torch.zeros_like(x_last)
            x = x_last
            for i in indices:
                t = torch.tensor([i] * x.shape[0], device=current_device)
                last_step_flag = (use_last_step and i==indices[-1])
                model_input = torch.cat((img, x), dim=1)
                x, cur_fine_probs = self.p_sample(model_input, cur_fine_probs, t)

                if last_step_flag:
                    x =  x.sigmoid()
                else:
                    sample_noise = torch.rand(size=x.shape, device=x.device)
                    fine_map = (sample_noise < cur_fine_probs).float()
                    pred_x_start = (x >= 0).float()
                    x = pred_x_start * fine_map + x_last * (1 - fine_map)
            res.append(x)
            fine_probs.append(cur_fine_probs)
        res = torch.cat(res, dim=0)
        fine_probs = torch.cat(fine_probs, dim=0)
        return res, fine_probs

def p_sample(self, model_input, cur_fine_probs, t):
        pred_logits = self.denoise_model(model_input, t)
        t = t[0].item()
        x_start_fine_probs = 2 * torch.abs(pred_logits.sigmoid() - 0.5)
        beta_cumprod = self.betas_cumprod[t]
        beta_cumprod_prev = self.betas_cumprod_prev[t]
        p_c_to_f = x_start_fine_probs * (beta_cumprod_prev - beta_cumprod) / (1 - x_start_fine_probs*beta_cumprod)
        cur_fine_probs = cur_fine_probs + (1 - cur_fine_probs) * p_c_to_f
        return pred_logits, cur_fine_probs

def mask2bbox(mask):
    x_any = mask.any(axis=0)
    y_any = mask.any(axis=1)
    x = np.where(x_any)[0]
    y = np.where(y_any)[0]
    x_1, x_2 = x[0], x[-1] + 1
    y_1, y_2 = y[0], y[-1] + 1
    return x_1, y_1, x_2, y_2

def _do_paste_mask(masks, object_coors, img_metas):
    device = masks.device
    img_h, img_w = img_metas[0]['ori_shape'][:2]
    x0_int, y0_int = 0, 0
    x1_int, y1_int = img_w, img_h
    x0, y0, x1, y1 = torch.split(object_coors, 1, dim=1)  # each is Nx1

    N = masks.shape[0]

    img_y = torch.arange(y0_int, y1_int, device=device).to(torch.float32) + 0.5
    img_x = torch.arange(x0_int, x1_int, device=device).to(torch.float32) + 0.5
    img_y = (img_y - y0) / (y1 - y0) * 2 - 1
    img_x = (img_x - x0) / (x1 - x0) * 2 - 1
    # img_x, img_y have shapes (N, w), (N, h)
    # IsInf op is not supported with ONNX<=1.7.0
    if not torch.onnx.is_in_onnx_export():
        if torch.isinf(img_x).any():
            inds = torch.where(torch.isinf(img_x))
            img_x[inds] = 0
        if torch.isinf(img_y).any():
            inds = torch.where(torch.isinf(img_y))
            img_y[inds] = 0

    gx = img_x[:, None, :].expand(N, img_y.size(1), img_x.size(1))
    gy = img_y[:, :, None].expand(N, img_y.size(1), img_x.size(1))
    grid = torch.stack([gx, gy], dim=3)

    img_masks = F.grid_sample(
        masks.to(dtype=torch.float32), grid, align_corners=False)

    return img_masks[:, 0]

def _get_object_input(self, img, coarse_masks, img_metas, current_device):
        img_h, img_w = img_metas[0]['img_shape'][:2]
        object_imgs, object_masks, object_coors = [], [], []
        model_size = self.test_cfg.get('model_size', 256)
        pad_width = self.test_cfg.get('pad_width', 0)

        for mask in coarse_masks:
            x_1, y_1, x_2, y_2 = mask2bbox(mask)
            x_1_ob = max(0, x_1 - pad_width)
            x_2_ob = min(img_w, x_2 + pad_width)
            y_1_ob = max(0, y_1 - pad_width)
            y_2_ob = min(img_h, y_2 + pad_width)
            object_img = img[:, :, y_1_ob: y_2_ob, x_1_ob: x_2_ob]
            object_mask = torch.tensor(mask[y_1_ob: y_2_ob, x_1_ob: x_2_ob], 
                                        device=current_device,
                                        dtype=torch.float32)
            object_imgs.append(F.interpolate(object_img, size=(model_size, model_size), mode='bilinear'))
            object_masks.append(F.interpolate(object_mask.unsqueeze(0).unsqueeze(0), size=(model_size, model_size), mode='bilinear'))
            object_coors.append(torch.tensor((x_1_ob, y_1_ob, x_2_ob, y_2_ob), device=current_device))
        object_imgs = torch.cat(object_imgs, dim=0)
        object_masks = torch.cat(object_masks, dim=0)
        object_coors = torch.stack(object_coors, dim=0)
        object_masks = (object_masks>= 0.5).float()
        return object_imgs, object_masks, object_coors
