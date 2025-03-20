# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

#  Credit : The foundational code was written by Kevin Karol

import csv
import numpy as np
import numpy.typing as npt
from pathlib import Path

import h5py


class HDF5Deserializer:
    """Class that makes it easy to process hdf5 files for the halo motion suite"""

    def __init__(self, file_path: Path, check_validity: bool = True, label_name: str = "labels") -> None:
        """Extract metadata for fast processing"""
        # Default - track the order when groups added instead of doing alphabetically
        h5py.get_config().track_order = True

        self._label_name = label_name
        self._file_path = file_path
        self._all_datasets: dict[str, h5py.Dataset] = {}
        self._all_datacagegories: dict[str, h5py.Group] = {}

        self._fh = h5py.File(self._file_path, "r")
        self._fh.visititems(self._extract_datasets)
        if check_validity:
            assert self.is_valid(), f"File does not follow Halo conventions: {file_path}"

    def is_valid(self) -> bool:
        """Checks to make sure layout of data and sizes are correct"""
        # Ensure that each data category has a spec and all data is the same size
        for category_name, group in self._all_datacagegories.items():
            label_key = [key for key in list(group.keys()) if self._label_name in key]
            if len(label_key) == 0:
                print(f"Skipping validation on {category_name}")
                continue
            label_key = group[label_key[0]].name

            # Ensure that all dimensions match
            number_entries = None
            entry_dimension = group[label_key].shape[0]
            for dataset in group.values():
                # Skip labels and quats - they have a different dimensional requirement
                if dataset.name == label_key or "quat" in dataset.name:
                    print(f"Skipping validation on {dataset.name}")
                    continue

                candidate_entries = dataset.shape[0]
                candidate_dimension = dataset.shape[1]
                if number_entries is not None:
                    if number_entries != candidate_entries:
                        return False
                    if entry_dimension != candidate_dimension:
                        return False

                number_entries = candidate_entries
                entry_dimension = candidate_dimension
        return True

    def get_dataset(self, data_path: str, data_range: tuple[int, int] | None = None):
        dataset = self._all_datasets[data_path]
        if data_range is None:
            data_range = (0, dataset.shape[0])
        return dataset[data_range[0] : data_range[1]]

    def get_labels_for_dataset(self, hdf5_dataset: h5py.Dataset) -> h5py.Dataset | None:
        """The expectation is that a spec lives in the same parent folder as the data"""
        label_key = [key for key in list(hdf5_dataset.parent.keys()) if self._label_name in key]
        if len(label_key) == 0:
            return None
        return hdf5_dataset.parent[label_key[0]]

    def get_human_readable_datatype(self, hdf5_dataset: h5py.Dataset) -> str:
        """Returns the datatype that we use to represent types across python/cpp"""
        return "string" if self._dtype_is_string(hdf5_dataset) else "eigen"

    def get_data_paths(self) -> list[str]:
        """Returns the full path to all data stored in the file"""
        return list(self._all_datasets.keys())

    def print_data_info(self) -> None:
        """Pretty print information about data in this file for c++ usage"""
        for full_name, dataset in self._all_datasets.items():
            type_rep = self.get_human_readable_datatype(dataset)
            print(f"{full_name} - {type_rep} - {dataset.maxshape}")

    def save_types_for_cpp(self, output_path: Path) -> None:
        """Writes a file that stores data paths, and types for easy parsing by c++ library"""
        with open(output_path, mode="w", newline="") as file_handle:
            writer = csv.writer(file_handle)
            for full_name, dataset in self._all_datasets.items():
                type_rep = self.get_human_readable_datatype(dataset)
                metadata = [full_name, type_rep, len(dataset.shape), dataset.shape]
                writer.writerow(metadata)

    def print_labels_at_path(self, data_path: str) -> None:
        """Print all labels for the data at the path"""
        labels = self.get_labels_at_path(data_path)
        print(labels)

    def get_labels_at_path(self, data_path: str) -> h5py.Dataset | None:
        """Gets all labels for the data at the path"""
        dataset = self._all_datasets[data_path]
        labels = self.get_labels_for_dataset(dataset)
        if labels is None:
            return None
        else:
            return labels[: labels.shape[0]].astype(str).tolist()

    def access_data_by_labels(
        self, data_path: str, target_labels: list[str], data_range: tuple[int, int] | None = None
    ) -> npt.NDArray:
        """Splice out the data associated with each label."""
        dataset = self._all_datasets[data_path]
        dataset_labels = self.get_labels_for_dataset(dataset)
        raw_labels = dataset_labels[: dataset_labels.shape[0]].astype(str).tolist()

        # Create a mapping from label to index
        label_to_index = {label: index for index, label in enumerate(raw_labels)}

        # Get indices for the target labels, ensuring they are in the same order as target_labels
        idxs_for_labels = []
        for label in target_labels:
            if label in label_to_index:
                idxs_for_labels.append(label_to_index[label])
            else:
                raise ValueError(f"Label '{label}' not found in dataset labels.")

        idxs_for_labels = np.array(idxs_for_labels)

        if data_range is None:
            data_range = (0, dataset.shape[0])

        # Sort the indices and keep track of the order
        sorted_indices = np.sort(idxs_for_labels)
        sort_order = np.argsort(idxs_for_labels)
        inverse_sort_order = np.argsort(sort_order)

        # Retrieve data using sorted indices
        data = dataset[data_range[0] : data_range[1], sorted_indices]

        # Reorder the columns to match the original order of target_labels
        data = data[:, inverse_sort_order]
        return data

    def print_tree(self):
        """Public interface for printing hierarchical tree"""
        self._fh.visititems(self._print_tree)

    def check_dataset_exists(self, data_path: str) -> bool:
        return data_path in self._fh

    def __del__(self):
        self._fh.close()

    def _dtype_is_string(self, hdf5_dataset: h5py.Dataset) -> bool:
        """Indicates that data stored in this dataset consists of strings"""
        return isinstance(hdf5_dataset.dtype, type(np.dtype("O")))

    def _dtype_is_np(self, hdf5_dataset: h5py.Dataset) -> bool:
        """Indicates that data in this dataset is a numpy array"""
        return isinstance(hdf5_dataset.dtype, type(np.dtype("<f8")))

    def _extract_datasets(self, full_name: str, hdf5_level: h5py.Dataset | h5py.Group) -> None:
        """Adds all datasets to the quick lookup dictionary"""
        if isinstance(hdf5_level, h5py.Dataset):
            self._all_datasets[full_name] = hdf5_level
            self._all_datacagegories[hdf5_level.parent.name] = hdf5_level.parent

    def _print_tree(self, name: str, obj: h5py.File, level: int = 0) -> None:
        """Prints the hierarchical tree structure of the hdf5 file"""
        if "/" in name:
            return
        space = "\t" * level
        print(f"{space}{name}")

        if isinstance(obj, h5py.Group):
            for key in obj.keys():
                self._print_tree(key, obj[key], level + 1)
        elif isinstance(obj, h5py.Dataset):
            if self._dtype_is_string(obj):
                if isinstance(obj[()], bytes):
                    print(space, "\t", obj[()].decode("utf-8"))
                else:
                    contents = obj[:]
                    decoded_contents = [item.decode("utf-8") if isinstance(item, bytes) else item for item in contents]
                    print(space, "\t", ", ".join(decoded_contents))
            else:
                print(f"{space}    Shape: {obj.shape}, Dtype: {obj.dtype}")
