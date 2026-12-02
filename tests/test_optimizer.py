"""Memory-bounded parameter groups preserve the AdamW update rule."""

import unittest
import torch

from tacwam.trainer import _optimizer_param_groups


class OptimizerTests(unittest.TestCase):
    def test_grouping_preserves_parameter_order_and_large_individual_tensors(self):
        parameters = [torch.nn.Parameter(torch.empty(n, device="meta")) for n in (8, 4, 20, 2)]
        groups = _optimizer_param_groups(parameters, max_elements=10)
        self.assertEqual([[p.numel() for p in g["params"]] for g in groups], [[8], [4], [20], [2]])
        self.assertEqual([id(p) for g in groups for p in g["params"]], [id(p) for p in parameters])

    def test_grouped_and_single_group_adamw_match(self):
        torch.manual_seed(42)
        first = [torch.nn.Parameter(torch.randn(n)) for n in (3, 4, 5)]
        second = [torch.nn.Parameter(p.detach().clone()) for p in first]
        kwargs = dict(lr=1e-4, weight_decay=1e-2, betas=(0.9, 0.95), foreach=False, fused=False)
        single = torch.optim.AdamW(first, **kwargs)
        grouped = torch.optim.AdamW(_optimizer_param_groups(second, max_elements=5), **kwargs)
        for _ in range(3):
            for left, right in zip(first, second):
                left.grad = torch.randn_like(left)
                right.grad = left.grad.clone()
            single.step()
            grouped.step()
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
