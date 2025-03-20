# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

from __future__ import annotations

import math
import os
import torch
import warnings

from rsl_rl.env import VecEnv
from rsl_rl.utils.hdf5_deserializer import HDF5Deserializer


class MotionDataset:
    """
    Motion Dataset and DataLoader for Kinematic trajectories.

    This class loads kinematic trajectory data (offline dataset) and provides
    efficient sampling utilities to support reinforcement learning or control algorithms.
    """

    def __init__(self, cfg: dict, env: VecEnv, obs_name: str, device: torch.device, load_data: bool = True):
        """
        Initializes the MotionDataset object.

        Args:
            cfg (dict): Configuration dictionary defining dataset paths, asset names, and sampling parameters.
                Required keys:
                    - 'robot_asset_name' (str): Name of the robot asset in the environment.
                    - 'tasks_dir' (str): Directory path containing task subfolders with datasets.
                    - 'task_folder_name' (str): Name of the folder inside 'tasks_dir' containing dataset files.
                    - 'horizon' (int): Number of consecutive timesteps to sample from trajectories.
                    - 'time_traj_paths' (list[str]): Paths in the HDF5 file to the time trajectory data.
                    - 'body_traj_paths' (list[str]): Paths in the HDF5 file to the body trajectory data.
                    - 'joint_traj_paths' (list[str]): Paths in the HDF5 file to the joint trajectory data.
                    - 'articulated_body_name' (str): Root path for robot data in the HDF5 hierarchy.
            env (VecEnv): Vectorized environment, providing access to robot assets and time step.
            obs_name (str): The observation key for which data is being loaded.
            device (torch.device): The device (CPU/GPU) for loading and processing the dataset.
            load_data (bool): Whether to load the data at initiallization.
        """

        required_cfg_keys = [
            "robot_asset_name",
            "tasks_dir",
            "task_folder_name",
            "horizon",
            "time_traj_paths",
            "body_traj_paths",
            "joint_traj_paths",
            "articulated_body_name",
        ]

        # Validate that all required keys are in the cfg
        missing_keys = [key for key in required_cfg_keys if key not in cfg]
        if missing_keys:
            raise KeyError(f"Missing required config keys: {missing_keys}")

        self.cfg = cfg
        self.device = device
        self.policy_dt = env.unwrapped.step_dt  # Simulation step time.

        # Retrieve robot articulation object.
        self._robot = env.unwrapped.scene[cfg["robot_asset_name"]]

        # Setup task directory and retrieve contents.
        self._resolve_folder_path()

        self.horizon = cfg["horizon"]  # Number of consecutive time steps sampled per sequence.

        if load_data:
            # Load dataset files and process trajectories into tensors.
            self._robot_labels, self._robot_data, self._traj_index_map, self._traj_lengths = (
                self._construct_dataset_from_files()
            )

            # Define the desired observation terms from the environment's observation manager.
            self.desired_labels = env.unwrapped.observation_manager.active_terms[obs_name]

            # Extract time-related properties.
            time_data = self._robot_data["time"]
            self._num_trajectories = time_data.shape[0]
            self._traj_max_length = time_data.shape[1]
            self._traj_max_duration = torch.max(time_data[:, -1]).item()
            self._traj_max_length_idx = torch.argmax(time_data[:, -1]).item()

            # Precompute valid sample indices across trajectories.
            self._build_samplable_indices()

            print(self)

    """
    Public Operations
    """

    def sample_sequences(self, batch_size: int) -> torch.Tensor:
        """
        Samples batched sequences of consecutive states from the dataset.

        Sampling ensures:
        - Uniform random sampling across trajectories.
        - Sequences are contiguous (of length `horizon`) and do not cross trajectory boundaries.
        - No sequences go beyond the valid length of their source trajectory.

        Sampling mechanism:
        - `data_indices` holds the *valid* start indices of sequences of length `horizon`.
        - Uniform sampling is performed from `data_indices`.
        - Sequences are gathered and stacked, returning a batch of size `[batch_size, horizon * features]`.

        Args:
            batch_size (int): The number of sequences to sample.

        Returns:
            torch.Tensor: Tensor of shape `[batch_size, horizon * feature_dim]` where `feature_dim`
            is the concatenated observation size across `desired_labels`.
        """

        # Sample start indices uniformly from valid data_indices.
        sample_start_indices = self.data_indices[
            torch.multinomial(
                torch.ones(self.num_samples), num_samples=batch_size, replacement=(batch_size > self.num_samples)
            )
        ]  # Shape: [batch_size]

        # For each start index, create a range for the horizon.
        # Example: If start index is t, range is [t, t+1, ..., t+h-1]
        horizon_indices = sample_start_indices.unsqueeze(1) + torch.arange(self.horizon).unsqueeze(0)
        # Shape: [batch_size, horizon]

        # Flatten trajectories from [N_trajectories, T, features] to [N_trajectories * T, features]
        flattened_data = torch.flatten(
            torch.concat([self._robot_data[key] for key in self.desired_labels], dim=-1), start_dim=0, end_dim=1
        )

        # Extract sequences for each set of horizon indices.
        sequences = flattened_data[horizon_indices]  # Shape: [batch_size, horizon, feature_dim]

        # Flatten each sequence into a vector: [batch_size, horizon * feature_dim]
        return torch.flatten(sequences, start_dim=1)

    def get_body_id(self, body_name: str) -> int:
        """Returns the label index for a given body name."""
        return self._robot_labels[body_name]

    def mini_batch_generator(self, num_mini_batch, mini_batch_size):
        """
        Generator that yields mini-batches of sequences.

        Args:
            num_mini_batch (int): Number of mini-batches to yield.
            mini_batch_size (int): The size of each mini-batch.
        """
        for _ in range(num_mini_batch):
            yield self.sample_sequences(mini_batch_size).to(self.device)

    """
    Internal Helpers
    """

    def _resolve_folder_path(self):
        """
        Checks the dataset directory and retrieves its contents.
        """
        task_dir = os.path.join(self.cfg["tasks_dir"], self.cfg["task_folder_name"])
        if not os.path.exists(task_dir):
            raise ValueError(f"Task directory does not exist: {task_dir}")

        self._task_dir_content = os.listdir(task_dir)
        self._task_dir_content.sort()

    def _build_samplable_indices(self):
        """
        Precomputes valid starting indices across all trajectories.

        For each trajectory:
        - Sequences of length `horizon` are only valid if they don't exceed the trajectory's actual length.
        - Indices for each trajectory are offset to allow indexing into the flattened data tensor.

        Result:
        - `self.data_indices` holds valid starting indices across the *entire* dataset.
        - `self.num_samples` gives the total number of valid starting points.
        """
        num_trajectories = len(self._robot_data["pos"])

        indices = [torch.arange(self._traj_lengths[0] - self.horizon + 1)]
        # Offset by cumulative sum of trajectory lengths.
        for i in range(1, num_trajectories):
            indices.append(torch.arange(self._traj_lengths[i] - self.horizon + 1) + indices[i - 1][-1])

        self.data_indices = torch.concatenate(indices)
        self.num_samples = len(self.data_indices)

    def _linear_interpolate_to_physics_step(self, data: torch.Tensor, time_step: float) -> torch.Tensor:
        """
        Interpolates trajectory data to match the simulation time step.

        Note:
            This interpolation should only be applied to data represented in **linear spaces**.
            Do **not** use this method for data lying on **non-linear manifolds** (e.g., orientations
            represented as quaternions or angles), as linear interpolation can produce incorrect results.

        Args:
            data (torch.Tensor): Input data, shape `[batch_size, horizon, feature_dim]`.
            time_step (float): Time step of the original trajectory data.

        Returns:
            torch.Tensor: Interpolated data aligned with `policy_dt`.
        """
        if not math.isclose(self.policy_dt, time_step, rel_tol=1e-5):
            batch_size, horizon, *extra_dims = data.shape
            data_reshaped = data.view(batch_size, horizon, -1).permute(0, 2, 1)

            interpolated_data = torch.nn.functional.interpolate(
                data_reshaped,
                scale_factor=(time_step / self.policy_dt),
                mode="linear",
                align_corners=True,
            ).permute(0, 2, 1)

            interpolated_data = interpolated_data.view(batch_size, interpolated_data.shape[1], *extra_dims)
            return interpolated_data
        return data

    def _construct_dataset_from_files(self) -> tuple[dict[str, int], dict[str, torch.Tensor], dict[str, int]]:
        """
        Builds the dataset by reading and processing all trajectory files.

        Pads each trajectory to the maximum trajectory length found across tasks
        to allow stacking them into a single tensor.

        Returns:
            Tuple containing:
                - labels_dict: Label-to-index mapping.
                - dataset_dict: Dictionary of tensors, one per data type.
                - traj_index_map: Mapping from filename to trajectory index.
                - data_lengths: Lengths of individual trajectories (before padding).
        """
        dataset_dict = {}
        traj_index_map = {}
        data_lists_dict = {}
        traj_max_length = 0
        data_lengths = []
        labels_dict = {}

        for index, traj_file_name in enumerate(self._task_dir_content):
            traj_index_map[traj_file_name] = index
            file_path = os.path.join(self.cfg["tasks_dir"], self.cfg["task_folder_name"], traj_file_name)

            labels_dict, data_dict = self._load_robot_data(file_path)

            time_step = (data_dict["time"][1:] - data_dict["time"][:-1]).mean().item()

            for data_name, data in data_dict.items():
                interpolated_data = self._linear_interpolate_to_physics_step(data.unsqueeze(0), time_step).squeeze(0)

                if data_name in data_lists_dict:
                    data_lists_dict[data_name].append(interpolated_data)
                else:
                    data_lists_dict[data_name] = [interpolated_data]

            traj_max_length = max(traj_max_length, interpolated_data.size(0))
            data_lengths.append(interpolated_data.size(0))

        # Stack all trajectories into one torch tensor
        for data_name, data_list in data_lists_dict.items():
            # Pad trajecotries to maximum size
            for task_index in range(len(data_list)):
                pad_size = traj_max_length - data_list[task_index].size(0)
                if pad_size > 0:
                    padding = data_list[task_index][-1:].expand(pad_size, *data_list[task_index].shape[1:])
                    data_list[task_index] = torch.cat([data_list[task_index], padding], dim=0)

            dataset_dict[data_name] = torch.stack(data_list).to(device=self.device)
            print("\n\t", data_name, " --> ", dataset_dict[data_name].shape)

        return labels_dict, dataset_dict, traj_index_map, torch.tensor(data_lengths)

    """
    Time, Joint, and Body Trajectory Loader
    """

    def _load_robot_data(self, file_path: str) -> tuple[dict[str, int], dict[str, torch.Tensor]]:
        """
        Loads and parses trajectory data from a single file.

        Args:
            file_path (str): Path to the HDF5 file.

        Returns:
            Tuple containing:
                - labels_dict: Label-to-index mapping.
                - traj_dict: Dictionary of trajectory tensors.
        """
        self.hdf5_deserializer = HDF5Deserializer(file_path, check_validity=True)
        self.hdf5_deserializer.print_data_info()

        time = self._load_trajectories(self.cfg["time_traj_paths"])["traj"]["time"].unsqueeze(-1)
        body_data = self._load_trajectories(self.cfg["body_traj_paths"])
        joint_data = self._load_trajectories(self.cfg["joint_traj_paths"], self._robot.joint_names)

        # Remove joint offsets in loaded data
        joint_data["traj"]["pos"] -= self._robot.data.default_joint_pos[0:1, :]
        joint_data["traj"]["vel"] -= self._robot.data.default_joint_vel[0:1, :]

        labels_dict = {**joint_data["label_indices"], **body_data["label_indices"]}
        traj_dict = {"time": time, **joint_data["traj"], **body_data["traj"]}
        return labels_dict, traj_dict

    def _load_trajectories(
        self,
        data_paths: list[str],
        labels: list[str] | None = None,
        data_range: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor | int]:
        """
        Retrieves the body trajectories

        Args:
            data_paths : Contains HDF5 paths, relative to the articulated_body_name, pointing to the desired data.
            labels : Contains the labels to retrieve data for (default None)
                Note:
                    If the labels are given, the function will return only the data defined in the labels.
                    Otherwise the function will return all the data.
            data_range : Contains tuples defining the desired data ranges (default None)
                Note:
                    If the ranges are given, the function will only return data within the defined ranges.
                    Otherwise, it will return all the data.
            Note:
                This function also depends on self.cfg.articulated_body_name (defined in ArticulatedDataLoaderCfg): Defines the hierarchical path of the robot data as defined in the hdf5

        Returns:
            A dictionary containing the trajectories and their corresponding labels.
        """

        data_dict = {"traj": {}, "label_indices": {}}
        label_idx_retrieved = False
        for path in data_paths:
            data_path = self.cfg["articulated_body_name"] + path
            # Skip to next iteration if the dataset does not exit
            if not self.hdf5_deserializer.check_dataset_exists(data_path):
                warnings.warn(f"Skipped '{data_path}': dataset does not exist or is empty.", category=UserWarning)
                continue

            # Save dict of label indices
            if not label_idx_retrieved:
                # get labels if none are provided
                if labels is None:
                    labels = self.hdf5_deserializer.get_labels_at_path(data_path)
                # get label indices if labels were retrieved
                if labels is not None:
                    data_dict["label_indices"] = {label: idx for idx, label in enumerate(labels)}
                    label_idx_retrieved = True

            # Get data by labels if they're provided or retrieve the entire dataset
            if labels is None:
                data = self.hdf5_deserializer.get_dataset(data_path, data_range)
            else:
                data = self.hdf5_deserializer.access_data_by_labels(data_path, labels, data_range)
            #   convert to torch tensor
            data = torch.tensor(data[:], device=self.device, dtype=torch.float32)
            #   squeeze second and last dimension if it's 1
            if len(data.shape) > 1 and data.shape[1] == 1:
                data = data.squeeze(axis=1)
            #   use last part of the hierarchical data_path as the key
            data_dict["traj"][data_path.split("/")[-1]] = data

        return data_dict

    """
    String Representation
    """

    def __str__(self) -> str:
        msg = f"Dataset directory: {self.cfg['tasks_dir']}"
        msg += f"\n\tTask folder name: {self.cfg['task_folder_name']}"
        msg += f"\n\tTrajectory duration: {self._traj_max_duration:.2f} s"
        msg += f"\n\tTrajectory length: {self._traj_max_length}"
        msg += f"\n\tTask to Index Mapping: {self._traj_index_map}"
        return msg
