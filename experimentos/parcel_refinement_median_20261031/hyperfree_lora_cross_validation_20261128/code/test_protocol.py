import unittest

from protocol import presentations, split_membership


class ProtocolTests(unittest.TestCase):
    def test_mixture_has_four_real_slots_and_one_synthetic(self):
        producers = [presentations(pid, 2, 42) for pid in range(1000)]
        self.assertTrue(all(len(slots) == 5 and slots[-1] == 'synthetic'
                            and set(slots[:4]) <= {'hrnet','unet2d'} for slots in producers))
        hrnet = sum(slots.count('hrnet') for slots in producers)
        self.assertLess(abs(hrnet - 2000), 150)
        self.assertNotEqual(producers, [presentations(pid, 3, 42) for pid in range(1000)])

    def test_frozen_attention_keeps_fp32_values(self):
        import torch
        from HyperFree.modeling.image_encoder import add_decomposed_rel_pos

        g = torch.Generator().manual_seed(123)
        q = torch.randn((4, 36, 8), generator=g)
        position = torch.randn((11,8), generator=g)
        scores = torch.randn((4,36,36), generator=g)
        expected = add_decomposed_rel_pos(scores.clone(),q,position,position,(6,6),(6,6))
        with torch.inference_mode():
            actual = add_decomposed_rel_pos(scores.clone(),q,position,position,(6,6),(6,6))
        self.assertTrue(torch.equal(expected,actual))

    def test_each_fold_is_held_out_exactly_once(self):
        parts = [split_membership(split) for split in range(1, 6)]
        self.assertEqual(sorted(p['test'][0] for p in parts), [1, 2, 3, 4, 5])
        self.assertEqual(parts[1], {'train':[2,3,4],'val':[5],'test':[1]})
        for p in parts:
            self.assertEqual(sorted(p['train']+p['val']+p['test']), [1, 2, 3, 4, 5])


if __name__ == '__main__':
    unittest.main()
