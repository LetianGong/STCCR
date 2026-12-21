import unittest

import torch

from model.social import SocialAttention


class SocialTests(unittest.TestCase):
    def test_attention_matches_dense_reference_and_gradients(self):
        torch.manual_seed(3)
        edges = torch.tensor([[0, 1, 2], [1, 0, 1]])
        layer = SocialAttention(4, 3, edges)
        self.assertEqual(layer.edges.shape, (2, 8))
        values = torch.randn(4, 3, requires_grad=True)
        left, right = layer.attention(values).unbind(1)
        logits = torch.nn.functional.leaky_relu(left[:, None] + right, 0.2)
        valid = torch.eye(4, dtype=torch.bool)
        valid[0, 1] = valid[1, 0] = valid[1, 2] = valid[2, 1] = True
        ref = logits.masked_fill(~valid, -torch.inf).softmax(1) @ layer.projection(values)
        out = layer(values, torch.arange(4))
        torch.testing.assert_close(out, ref.sigmoid())
        out.sum().backward()
        for param in [values, *layer.parameters()]:
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_reject_invalid_ids(self):
        with self.assertRaises(ValueError):
            SocialAttention(2, 3, torch.tensor([[0], [2]]))
