import math
import unittest
import torch
from parcel_segrefiner import pilot

try:
    from parcel_segrefiner.delineation_losses import (masked_dice_loss, soft_inner_boundary,
        masked_boundary_dice_loss, masked_edge_loss, masked_distance_boundary_loss, ParcelDelineationLoss)
except ImportError:
    masked_dice_loss = soft_inner_boundary = masked_boundary_dice_loss = None
    masked_edge_loss = masked_distance_boundary_loss = ParcelDelineationLoss = None


class DelineationLossTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(masked_dice_loss, 'Delineation losses are not implemented')

    def test_macro_dice_numerical_and_void_complement(self):
        logits = torch.tensor([[[[math.log(4), -math.log(4), 80.]]]], requires_grad=True)
        target = torch.tensor([[[[1., 0., 19.]]]])
        valid = torch.tensor([[[[True, True, False]]]])
        loss = masked_dice_loss(logits, target, valid)
        self.assertAlmostEqual(loss.item(), .2, places=5)
        loss.backward()
        self.assertEqual(logits.grad[..., 2].item(), 0.)
        self.assertLess(logits.grad[..., 0].item(), 0.)
        self.assertGreater(logits.grad[..., 1].item(), 0.)

    def test_empty_and_all_void_and_half_precision_are_finite(self):
        funcs = [masked_dice_loss, masked_boundary_dice_loss, masked_edge_loss, masked_distance_boundary_loss]
        for function in funcs:
            logits = torch.zeros(2, 1, 8, 8, dtype=torch.float16, requires_grad=True)
            target = torch.zeros_like(logits)
            valid = torch.ones_like(logits, dtype=torch.bool)
            loss = function(logits, target, valid)
            self.assertTrue(torch.isfinite(loss)); self.assertEqual(loss.dtype, torch.float32)
            empty = function(logits, target, ~valid)
            self.assertEqual(empty.item(), 0.)
            empty.backward()
            self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        # Empty foreground still receives background gradients with macro Dice.
        x = torch.zeros(1, 1, 8, 8, requires_grad=True)
        loss = masked_dice_loss(x, torch.zeros_like(x), torch.ones_like(x, dtype=torch.bool))
        loss.backward(); self.assertGreater(x.grad.min().item(), 0.)

    def test_boundaries_do_not_appear_from_uniform_image_padding(self):
        for value in [0., .5, 1.]:
            x = torch.full((1, 1, 5, 5), value)
            edge, valid = soft_inner_boundary(x, torch.ones_like(x, dtype=torch.bool))
            self.assertTrue(torch.equal(edge, torch.zeros_like(edge)))
            self.assertTrue(valid.all())

    def test_contours_ignore_void_neighborhood_values_and_gradients(self):
        target = torch.zeros(1, 1, 7, 7); target[..., 2:5, 2:5] = 1.
        valid = torch.ones_like(target, dtype=torch.bool); valid[..., 0, 0] = False
        for function in [masked_boundary_dice_loss, masked_edge_loss, masked_distance_boundary_loss]:
            a = torch.full_like(target, .3, requires_grad=True)
            b = a.detach().clone(); b[..., 0, 0] = -80.; b.requires_grad_()
            changed_target = target.clone(); changed_target[..., 0, 0] = 19.
            first = function(a, target, valid); second = function(b, changed_target, valid)
            self.assertEqual(first.item(), second.item(), function.__name__)
            second.backward()
            self.assertEqual(b.grad[..., 0, 0].item(), 0.)

    def test_known_inner_boundary_and_perfect_contour_losses(self):
        target = torch.tensor([[[[0., 1., 1., 1., 0.]]]])
        valid = torch.ones_like(target, dtype=torch.bool)
        boundary, support = soft_inner_boundary(target, valid)
        self.assertEqual(boundary.flatten().tolist(), [0., 1., 0., 1., 0.])
        logits = (2 * target - 1) * 80
        self.assertAlmostEqual(masked_boundary_dice_loss(logits, target, valid).item(), 0., places=6)
        self.assertAlmostEqual(masked_edge_loss(logits, target, valid).item(), 0., places=6)
        self.assertGreater(masked_edge_loss(torch.zeros_like(logits), target, valid).item(), 0.)

    def test_signed_distance_loss_value_and_gradient_directions(self):
        target = torch.tensor([[[[0., 1., 1., 1., 0.]]]])
        valid = torch.ones_like(target, dtype=torch.bool)
        logits = torch.zeros_like(target, requires_grad=True)
        loss = masked_distance_boundary_loss(logits, target, valid)
        # Known inner border at positions 1 and 3; phi=[1,0,-1,0,1]/sqrt(26).
        self.assertAlmostEqual(loss.item(), .1/math.sqrt(26), places=6)
        loss.backward()
        self.assertGreater(logits.grad[..., 0].item(), 0.)
        self.assertLess(logits.grad[..., 2].item(), 0.)
        self.assertEqual(logits.grad[..., 1].item(), 0.)
        good = masked_distance_boundary_loss((2*target-1)*80, target, valid)
        bad = masked_distance_boundary_loss((1-2*target)*80, target, valid)
        self.assertLess(good.item(), bad.item())

    def test_distance_has_no_boundary_when_only_void_separates_regions(self):
        target = torch.tensor([[[[0., 0., 19., 1., 1.]]]])
        valid = target != 19
        x = torch.zeros_like(target, requires_grad=True)
        loss = masked_distance_boundary_loss(x, target, valid)
        self.assertEqual(loss.item(), 0.)
        loss.backward(); self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_combination_weights_are_used_in_actual_loss_and_gradients(self):
        x = torch.zeros(1, 1, 1, 2, requires_grad=True)
        target = torch.tensor([[[[1., 0.]]]])
        valid = torch.ones_like(target, dtype=torch.bool)
        pure, parts = ParcelDelineationLoss(bce_weight=0., dice_weight=1.)(x, target, valid)
        self.assertAlmostEqual(pure.item(), .5, places=5)
        self.assertIn('dice', parts)
        combined, parts = ParcelDelineationLoss(bce_weight=1., dice_weight=1.)(x, target, valid)
        self.assertAlmostEqual(combined.item(), math.log(2)+.5, places=5)
        combined.backward(); self.assertTrue(torch.isfinite(x.grad).all())
        for kwargs in [{'bce_weight': -1.}, {'boundary_weight': float('nan')}, {'bce_weight':0.}]:
            with self.assertRaises(ValueError): ParcelDelineationLoss(**kwargs)


class DelineationCandidateTests(unittest.TestCase):
    def test_new_loss_weights_are_accepted_and_invalid_weights_rejected(self):
        rows = [{'name':'dice','texture_weight':0.,'tanimoto_weight':0.,'bce_weight':0.,'dice_weight':1.},
                {'name':'bce_boundary','texture_weight':0.,'tanimoto_weight':0.,'boundary_weight':1.}]
        self.assertEqual(pilot.pilot_candidates({'loss_candidates':rows}),rows)
        for extra in [{'dice_weight':-1.}, {'edge_weight':float('inf')}, {'unknown_weight':1.},
                      {'dice_weight':0.,'bce_weight':0.}, {'dice_weight':1.,'texture_weight':5.}]:
            with self.assertRaises(ValueError):
                pilot.pilot_candidates({'loss_candidates':[{**rows[0],**extra}]})


if __name__=='__main__':unittest.main()
