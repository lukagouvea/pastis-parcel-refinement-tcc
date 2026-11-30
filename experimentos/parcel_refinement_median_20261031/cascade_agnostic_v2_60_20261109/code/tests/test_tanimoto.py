import math
import unittest

import torch

from parcel_segrefiner.legacy_optimization import DenoisingLoss
from parcel_segrefiner import pilot

try:
    from parcel_segrefiner.losses import masked_tanimoto_loss, OverlapDenoisingLoss
except ImportError:
    masked_tanimoto_loss = OverlapDenoisingLoss = None


class TanimotoTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(masked_tanimoto_loss, 'Masked Tanimoto loss is not implemented')

    def test_half_probabilities_have_hand_calculated_loss(self):
        logits = torch.zeros(1, 1, 1, 2)
        valid = torch.ones_like(logits, dtype=torch.bool)
        # p=(.5,.5), y=(1,0): foreground and complement Tanimoto = .5.
        self.assertAlmostEqual(masked_tanimoto_loss(logits, torch.tensor([[[[1., 0.]]]]), valid).item(), .5, places=5)
        # Empty foreground: foreground overlap ~0, background overlap = 2/3.
        self.assertAlmostEqual(masked_tanimoto_loss(logits, torch.zeros_like(logits), valid).item(), 2/3, places=5)

    def test_perfect_and_wrong_predictions(self):
        target = torch.tensor([[[[1., 0.]]]])
        logits = torch.tensor([[[[80., -80.]]]])
        valid = torch.ones_like(target, dtype=torch.bool)
        self.assertAlmostEqual(masked_tanimoto_loss(logits, target, valid).item(), 0., places=6)
        self.assertAlmostEqual(masked_tanimoto_loss(-logits, target, valid).item(), 1., places=5)

    def test_void_including_complement_has_no_value_or_gradient_effect(self):
        logits = torch.tensor([[[[0., -80., 0.]]]], requires_grad=True)
        target = torch.tensor([[[[1., 19., 0.]]]])
        valid = torch.tensor([[[[True, False, True]]]])
        loss = masked_tanimoto_loss(logits, target, valid)
        self.assertAlmostEqual(loss.item(), .5, places=5)
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 0, 1].item(), 0.)
        self.assertNotEqual(logits.grad[0, 0, 0, 0].item(), 0.)
        changed = logits.detach().clone(); changed[0, 0, 0, 1] = 80.
        self.assertEqual(masked_tanimoto_loss(changed, target * valid, valid).item(), loss.item())

    def test_all_void_samples_are_excluded_from_mean_and_all_void_is_zero(self):
        logits = torch.zeros(2, 1, 1, 2, requires_grad=True)
        target = torch.tensor([[[[1., 0.]]], [[[0., 0.]]]])
        valid = torch.tensor([[[[True, True]]], [[[False, False]]]])
        self.assertAlmostEqual(masked_tanimoto_loss(logits, target, valid).item(), .5, places=5)
        empty = masked_tanimoto_loss(logits, target, torch.zeros_like(valid))
        self.assertEqual(empty.item(), 0.)
        empty.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_large_half_precision_input_uses_finite_float32_reductions(self):
        logits = torch.zeros(1, 1, 512, 512, dtype=torch.float16, requires_grad=True)
        loss = masked_tanimoto_loss(logits, torch.zeros_like(logits), torch.ones_like(logits, dtype=torch.bool))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), 2/3, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_zero_weight_preserves_original_loss_and_gradient_exactly(self):
        torch.manual_seed(1)
        a = torch.randn(2, 1, 7, 7, requires_grad=True)
        b = a.detach().clone().requires_grad_()
        target = torch.randint(0, 2, a.shape).float()
        valid = torch.rand(a.shape) > .2
        old, _ = DenoisingLoss(0.)(a, target, valid)
        new, parts = OverlapDenoisingLoss(0., 0.)(b, target, valid)
        old.backward(); new.backward()
        self.assertEqual(old.item(), new.item())
        self.assertTrue(torch.equal(a.grad, b.grad))
        self.assertIn('tanimoto', parts)

    def test_combined_loss_adds_tanimoto_and_provides_zero_void_gradient(self):
        logits = torch.zeros(1, 1, 1, 3, requires_grad=True)
        target = torch.tensor([[[[1., 0., 19.]]]])
        valid = torch.tensor([[[[True, True, False]]]])
        loss, parts = OverlapDenoisingLoss(0., 1.)(logits, target, valid)
        self.assertAlmostEqual(loss.item(), math.log(2) + .5, places=5)
        self.assertAlmostEqual(parts['tanimoto'], .5, places=5)
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 0, 2].item(), 0.)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(pilot, 'pilot_candidates'), 'Named loss candidates are not implemented')

    def test_original_texture_candidates_remain_supported(self):
        self.assertEqual(pilot.pilot_candidates({'texture_weights': [5., 0.]}), [
            {'name': 'texture_5', 'texture_weight': 5., 'tanimoto_weight': 0.},
            {'name': 'texture_0', 'texture_weight': 0., 'tanimoto_weight': 0.}])

    def test_named_losses_are_validated_before_queue_preparation(self):
        rows = [{'name': 'bce', 'texture_weight': 0., 'tanimoto_weight': 0.},
                {'name': 'bce_tanimoto', 'texture_weight': 0., 'tanimoto_weight': 1.}]
        self.assertEqual(pilot.pilot_candidates({'loss_candidates': rows}), rows)
        for bad in ([rows[0], rows[0]], [{**rows[0], 'name': '../escape'}],
                    [{**rows[0], 'tanimoto_weight': -1}], [{**rows[0], 'tanimoto_weight': float('nan')}],
                    [{**rows[0], 'texture_weight': float('inf')}], []):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError): pilot.pilot_candidates({'loss_candidates': bad})
        with self.assertRaises(ValueError):
            pilot.pilot_candidates({'loss_candidates': rows, 'texture_weights': [0.]})


if __name__ == '__main__': unittest.main()
