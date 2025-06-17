#  Copyright (c) 2020 Preferred Networks, Inc.
#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from torch import nn


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, eps=1e-2, exclude_ids=None, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            exclude_ids (list[int]): List of indices which should not be normalized.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_count", torch.zeros(1).unsqueeze(0))

        # Boolean mask for normalization (True = normalize, False = exclude)
        mask = torch.ones(shape, dtype=torch.bool)
        if exclude_ids is not None:
            mask[exclude_ids] = False
        self.register_buffer("_mask", mask)

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values based on empirical values.

        Args:
            x (ndarray or Variable): Input values

        Returns:
            ndarray or Variable: Normalized output values
        """

        if self.training:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)
    
    def load_state_dict(self, state_dict, strict = True, assign = False):
        if '_count' not in state_dict:
            state_dict["_count"] = torch.zeros(1).unsqueeze(0)
        if '_mask' not in state_dict:
            state_dict["_mask"] = self._mask
            
        return super().load_state_dict(state_dict, strict, assign)

    @torch.jit.unused
    def update(self, x):
        """Learn input values without computing the output values of them"""

        if self.until is not None and self._count >= self.until:
            return

        count_x = x.shape[0]
        self._count += count_x
        rate = count_x / self._count

        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean

        # Update only for selected indices using `_mask`
        self._mean[:, self._mask] += rate * delta_mean[:, self._mask]
        self._var[:, self._mask] += rate * (var_x[:, self._mask] - self._var[:, self._mask] + delta_mean[:, self._mask] * (mean_x[:, self._mask] - self._mean[:, self._mask]))

        self._std = torch.sqrt(self._var)

    @torch.jit.unused
    def inverse(self, y):
        y_inv = y.clone()

        y_inv[:, self._mask] = y[:, self._mask] * (self._std[:, self._mask] + self.eps) + self._mean[:, self._mask]
        return y_inv
