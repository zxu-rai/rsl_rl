# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

import numpy as np
import torch
import unittest

from rsl_rl.storage import ReplayBuffer  # Update with the actual module name


class TestReplayBuffer(unittest.TestCase):
    def setUp(self):
        self.dim = 4  # Example feature dimension
        self.buffer_size = 100
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.replay_buffer = ReplayBuffer(dim=self.dim, buffer_size=self.buffer_size, device=self.device)

    def test_add(self):
        """Test that adding elements updates the buffer correctly."""
        elements = torch.rand(10, self.dim, device=self.device)
        self.replay_buffer.add(elements)

        # Check if the number of samples is correctly updated
        self.assertEqual(self.replay_buffer.num_samples, 10)

        # Check if the last added elements match the buffer content
        torch.testing.assert_close(self.replay_buffer.storage[:10], elements)

    def test_overwrite(self):
        """Test that the buffer correctly overwrites older samples when full."""
        elements = torch.rand(self.buffer_size, self.dim, device=self.device)
        self.replay_buffer.add(elements)

        # Add more elements beyond buffer size
        new_elements = torch.rand(10, self.dim, device=self.device)
        self.replay_buffer.add(new_elements)

        # The oldest 10 elements should be replaced
        torch.testing.assert_close(self.replay_buffer.storage[:10], new_elements)

    def test_mini_batch_generator(self):
        """Test that the mini-batch generator produces correctly sized batches."""
        elements = torch.rand(self.buffer_size, self.dim, device=self.device)
        self.replay_buffer.add(elements)

        num_mini_batch = 5
        mini_batch_size = 8

        for batch in self.replay_buffer.mini_batch_generator(num_mini_batch, mini_batch_size):
            self.assertEqual(batch.shape, (mini_batch_size, self.dim))
            self.assertEqual(batch.device, self.device)

    def test_mini_batch_generator_with_partial_buffer(self):
        """Test that the mini-batch generator works even when the buffer is not full."""
        elements = torch.rand(20, self.dim, device=self.device)
        self.replay_buffer.add(elements)

        num_mini_batch = 3
        mini_batch_size = 5

        for batch in self.replay_buffer.mini_batch_generator(num_mini_batch, mini_batch_size):
            self.assertEqual(batch.shape, (mini_batch_size, self.dim))
            for i in range(mini_batch_size):
                self.assertTrue(batch[i] in self.replay_buffer.storage[: self.replay_buffer.num_samples])


if __name__ == "__main__":
    unittest.main()
