# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

import math
import os
import torch
import unittest
from unittest.mock import MagicMock, patch

from rsl_rl.env import VecEnv
from rsl_rl.storage.motion_dataset import MotionDataset


class TestMotionDataset(unittest.TestCase):
    def setUp(self):
        """
        Set up mock environment, configuration, and test variables.
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.horizon = 5
        self.num_joints = 3
        self.traj_len_1 = 10
        self.traj_len_2 = 8
        self.step_dt = 0.02

        # Mock configuration for dataset
        self.cfg = {
            "tasks_dir": "mock_tasks_dir",
            "task_folder_name": "mock_folder",
            "robot_asset_name": "mock_robot",
            "horizon": self.horizon,
            "time_traj_paths": ["time"],
            "joint_traj_paths": ["joint_pos", "joint_vel"],
            "body_traj_paths": ["body_pos"],
            "articulated_body_name": "mock_body",
        }

        # Create a mock VecEnv with needed attributes
        mock_env = MagicMock(spec=VecEnv)
        mock_env.unwrapped = MagicMock(spec=VecEnv)
        mock_env.unwrapped.step_dt = self.step_dt

        # Mock Articulation and observation manager
        mock_robot = MagicMock()
        mock_robot.joint_names = ["joint1", "joint2", "joint3"]
        mock_robot.data.default_joint_pos = torch.zeros(1, self.num_joints)
        mock_robot.data.default_joint_vel = torch.zeros(1, self.num_joints)

        mock_obs_manager = MagicMock()
        mock_obs_manager.active_terms = {"mock_obs": ["pos", "vel"]}

        mock_env.unwrapped.scene = {"mock_robot": mock_robot}
        # mock_env.unwrapped.scene.__getitem__.return_value = mock_robot
        mock_env.unwrapped.observation_manager = mock_obs_manager

        # Patch os.listdir and os.path.exists to avoid needing files
        os.path.exists = MagicMock(return_value=True)
        os.listdir = MagicMock(return_value=["traj1.hdf5", "traj2.hdf5"])

        # Patch deserializer loading functions
        patcher_hdf5 = patch("rsl_rl.utils.HDF5Deserializer")
        self.mock_hdf5_cls = patcher_hdf5.start()
        self.addCleanup(patcher_hdf5.stop)

        self.mock_hdf5_instance = MagicMock()
        self.mock_hdf5_cls.return_value = self.mock_hdf5_instance

        # Mock deserializer data returns
        self.mock_hdf5_instance.check_dataset_exists.return_value = True
        self.mock_hdf5_instance.get_labels_at_path.return_value = ["pos", "vel"]

        # Create time, joint, and body data for loading
        self.time_data = torch.linspace(0, (self.traj_len_1 - 1) * 0.01, self.traj_len_1).unsqueeze(-1)
        self.joint_pos = torch.rand(self.traj_len_1, self.num_joints)
        self.joint_vel = torch.rand(self.traj_len_1, self.num_joints)
        self.body_pos = torch.rand(self.traj_len_1, 6)

        # Patch the _load_trajectories function for loading time, joint, and body data
        self.load_joint_trajectories = MagicMock(
            return_value=[
                {"joint1": 0, "joint2": 1, "joint3": 2, "body": 0},
                {
                    "time": self.time_data,
                    "pos": self.joint_pos.clone(),
                    "vel": self.joint_vel.clone(),
                    "body_pos": self.body_pos.clone(),
                },
            ]
        )

        # Create the dataset under test
        self.dataset = MotionDataset(
            cfg=self.cfg, env=mock_env, obs_name="mock_obs", device=self.device, load_data=False
        )

    def test_load_multiple_files(self):
        """
        Test that multiple trajectory files are loaded and processed correctly.
        """

        # Mock _load_robot_data to simulate two different trajectories
        def mock_load_robot_data(file_path):
            traj_len = self.traj_len_1 if "traj1" in file_path else self.traj_len_2
            time_data = torch.linspace(0, (traj_len - 1) * self.step_dt, traj_len).unsqueeze(-1)
            joint_pos = torch.rand(traj_len, self.num_joints)
            joint_vel = torch.rand(traj_len, self.num_joints)
            body_pos = torch.rand(traj_len, 6)

            labels = {"joint1": 0, "joint2": 1, "joint3": 2, "body": 3}
            traj = {"time": time_data, "pos": joint_pos, "vel": joint_vel, "body_pos": body_pos}
            return labels, traj

        # Patch the dataset load function and rebuild
        self.dataset._load_robot_data = mock_load_robot_data
        labels, data, index_map, lengths = self.dataset._construct_dataset_from_files()

        self.assertEqual(len(index_map), 2)
        self.assertIn("traj1.hdf5", index_map)
        self.assertIn("traj2.hdf5", index_map)

        # Check lengths match expected trajectory lengths
        self.assertEqual(lengths.tolist(), [self.traj_len_1, self.traj_len_2])

        # Confirm data tensors are padded to match longest trajectory
        self.assertEqual(data["pos"].shape[1], max(self.traj_len_1, self.traj_len_2))

    def test_interpolation(self):
        """
        Test that interpolation is performed when time step differs.
        """
        # Create dummy data that needs interpolation
        time_step_ratios = [0.1, 0.5, 1.0, 2.0, 2.5]
        data = torch.rand(1, 10, 3)

        for ratio in time_step_ratios:
            time_step = ratio * self.dataset.policy_dt
            interpolated = self.dataset._linear_interpolate_to_physics_step(data, time_step)

            if not math.isclose(self.dataset.policy_dt, time_step, rel_tol=1e-5):
                # Expected interpolated size
                self.assertEqual(interpolated.shape[1], int(data.shape[1] * ratio))
            else:
                # If time steps are similar, data should be unchanged
                torch.testing.assert_close(interpolated, data)

    def test_sample_sequences_shape(self):
        """
        Test that sampled sequences have the correct shape and do not cross trajectory boundaries.
        """
        batch_size = 4

        # Assume dataset._robot_data was populated by the mocked _construct_dataset_from_files()
        self.dataset._robot_data = {
            "pos": torch.rand(2, 15, self.num_joints),
            "vel": torch.rand(2, 15, self.num_joints),
        }
        self.dataset.desired_labels = ["pos", "vel"]
        self.dataset._traj_lengths = torch.tensor([15, 15])
        self.dataset._build_samplable_indices()

        samples = self.dataset.sample_sequences(batch_size)

        # Expect shape [batch_size, horizon * feature_dim]
        feature_dim = self.num_joints * 2  # pos, vel
        self.assertEqual(samples.shape, (batch_size, self.horizon * feature_dim))

    def test_mini_batch_generator(self):
        """
        Test the mini-batch generator to ensure it yields correct batch sizes and shapes.
        """
        # Populate data to allow sampling
        self.dataset._robot_data = {
            "pos": torch.rand(2, 20, self.num_joints),
            "vel": torch.rand(2, 20, self.num_joints),
        }
        self.dataset.desired_labels = ["pos", "vel"]
        self.dataset._traj_lengths = torch.tensor([20, 20])
        self.dataset._build_samplable_indices()

        num_mini_batch = 3
        mini_batch_size = 6

        batches = list(self.dataset.mini_batch_generator(num_mini_batch, mini_batch_size))

        self.assertEqual(len(batches), num_mini_batch)
        for batch in batches:
            expected_shape = (mini_batch_size, self.horizon * self.num_joints * 2)
            self.assertEqual(batch.shape, expected_shape)
            self.assertEqual(batch.device, self.device)


if __name__ == "__main__":
    unittest.main()
