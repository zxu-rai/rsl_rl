# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

import torch
import unittest

from rsl_rl.modules import Discriminator


class TestDiscriminator(unittest.TestCase):
    def setUp(self):
        self.input_size = 9
        self.output_size = 1
        self.hidden_sizes = [64, 32]
        self.batch_size = 64
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.discriminator = Discriminator(
            input_dim=self.input_size, hidden_layer_sizes=self.hidden_sizes, device=self.device
        )

    def test_compute_grad_penalty(self):
        """Test that the grad penalty has the correct shape and is actually differentiable wrt the network parameters."""
        x = torch.rand(self.batch_size, self.input_size, device=self.device)

        grad_pen = self.discriminator.compute_grad_penalty(x, lambda_=10)

        # Check grad_pen is a scalar tensor
        self.assertEqual(grad_pen.numel(), 1)
        self.assertEqual(grad_pen.ndim, 0)

        # Check grad_pen is not 0 (should only happen if the gradient is lost during some operation)
        self.assertTrue(grad_pen > 0)

        # NOTE: Allow unused is True because Pytorch sets it to False when computing the gradient wrt the inputs and
        # forgets about the network parameters, although there is actually a flowing gradient. However, loss.backwards
        # will still compute the network gradients correctly.
        self.assertTrue(
            torch.autograd.grad(grad_pen, self.discriminator.parameters(), allow_unused=True)[0].norm(2) > 0
        )

    def test_forward(self):
        """Test that the discriminator output has the correct shape and is differentiable wrt the netork parameters."""
        x = torch.rand(self.batch_size, self.input_size, device=self.device)
        x.requires_grad = True

        out = self.discriminator.forward(x)
        self.assertEqual(out.shape, (self.batch_size, self.output_size))
        self.assertTrue(torch.autograd.grad(out[0], self.discriminator.parameters())[0].norm(2) > 0)


if __name__ == "__main__":
    unittest.main()
