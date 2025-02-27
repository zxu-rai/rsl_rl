# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

import numpy as np
import torch
from collections.abc import Generator


class ReplayBuffer:
    """Fixed-size buffer to store experience tuples."""

    def __init__(self, dim: int, buffer_size: int, device: torch.device):
        """Initialize a ReplayBuffer object.
        Arguments:
            dim (int): size of the stored elements
            buffer_size (int): maximum size of buffer
        """
        self.storage = torch.zeros(buffer_size, dim).to(device)
        self.buffer_size = buffer_size
        self.device = device

        self.step = 0
        self.num_samples = 0

    def add(self, elements: torch.Tensor) -> None:
        """Add new elements to memory."""

        num_elements = elements.shape[0]
        start_idx = self.step
        end_idx = self.step + num_elements
        if end_idx > self.buffer_size:
            self.storage[self.step : self.buffer_size] = elements[: self.buffer_size - self.step]
            self.storage[: end_idx - self.buffer_size] = elements[self.buffer_size - self.step :]
        else:
            self.storage[start_idx:end_idx] = elements

        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_elements) % self.buffer_size

    def mini_batch_generator(self, num_mini_batch: int, mini_batch_size: int) -> Generator[torch.Tensor]:
        """For each step it samples a mini-batch from storage."""
        for _ in range(num_mini_batch):
            sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size)
            yield self.storage[sample_idxs].to(self.device)
