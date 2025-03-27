# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

import torch
import torch.nn as nn
import torch.utils.data
from torch import autograd


class Discriminator(nn.Module):
    """A fully-connected discriminator network for Adversarial approaches like AMP."""

    def __init__(
        self, input_dim: int, hidden_layer_sizes: list[int], grad_pen_target: float = 0.0, device: str = "cpu"
    ):
        """Initialize the Discriminator.

        Args:
            input_dim (int): Dimension of the input features.
            hidden_layer_sizes (list of int): List of hidden layer sizes.
            device (str): Device on which the model will be allocated (e.g., 'cpu' or 'cuda').
        """
        super().__init__()

        self.input_dim = input_dim
        self.device = device

        self.grad_pen_target = grad_pen_target

        layers = []
        curr_in_dim = self.input_dim
        for hidden_dim in hidden_layer_sizes:
            layers.append(nn.Linear(curr_in_dim, hidden_dim))
            layers.append(nn.ReLU())
            curr_in_dim = hidden_dim

        # A trunk of layers processing the input.
        self.trunk = nn.Sequential(*layers).to(device)
        # A final linear layer producing a single scalar output.
        self.head = nn.Linear(hidden_layer_sizes[-1], 1).to(device)

        self.trunk.train()
        self.head.train()

        disc_param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Discriminator network:\n{self}")
        print(f"Number of learnable parameters: {disc_param_count:,}\n")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the discriminator.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: The discriminator output for each input in the batch.
        """
        d = self.head(self.trunk(x))
        return d

    def compute_grad_penalty(self, state: torch.Tensor, lambda_: float = 20) -> torch.Tensor:
        """Compute the gradient penalty to enforce Lipschitz constraint.

        This penalty encourages the gradient norm with respect to the input
        to remain near zero. Often used in Wasserstein GANs with gradient penalty.

        In Wasserstein GANs, the inputs correspond only states drawn from the real sample dataset.

        Args:
            state (torch.Tensor): Input tensor on which the gradient penalty will be computed.
            lambda_ (float): Weight for the gradient penalty term.

        Returns:
            torch.Tensor: Scalar gradient penalty term.
        """
        state.requires_grad = True
        disc_score = self.forward(state)
        ones = torch.ones(disc_score.size(), device=disc_score.device)

        grad = autograd.grad(
            outputs=disc_score, inputs=state, grad_outputs=ones, create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        # Enforce that the grad norm approaches 0 (or a small value, typically 1 in WGAN-GP).
        grad_pen = (
            (grad.norm(2, dim=1) - self.grad_pen_target).pow(2)
            if self.grad_pen_target != 0
            else (grad.pow(2)).sum(dim=1)
        )
        grad_pen = 0.5 * lambda_ * grad_pen.mean()
        return grad_pen
