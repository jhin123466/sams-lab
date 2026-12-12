"""Lazy 3D-only PCQ LMDB adapter for Transformer-M."""

from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .wrapper import convert_to_single_emb


class PCQLMDBDataset(Dataset):
    def __init__(self, path, split, mean, std):
        self.path = os.path.join(path, f"{split}.lmdb")
        self.split = split
        self.mean = torch.tensor(float(mean), dtype=torch.float32)
        self.std = torch.tensor(float(std), dtype=torch.float32)
        self._env = None
        probe = lmdb.open(
            self.path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            max_readers=512,
        )
        with probe.begin() as txn:
            self._length = txn.stat()["entries"]
        probe.close()

    def _get_env(self):
        if self._env is None:
            self._env = lmdb.open(
                self.path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                max_readers=512,
            )
        return self._env

    def __len__(self):
        return self._length

    @lru_cache(maxsize=32)
    def __getitem__(self, index):
        index = int(index)
        with self._get_env().begin() as txn:
            payload = txn.get(str(index).encode())
        if payload is None:
            raise IndexError(index)
        row = pickle.loads(payload)

        x = torch.from_numpy(np.asarray(row["x"], dtype=np.int64))
        pos = torch.from_numpy(np.asarray(row["pos"], dtype=np.float32))
        y = torch.from_numpy(np.asarray(row["y"], dtype=np.float32))
        n_atoms = x.size(0)
        if pos.shape != (n_atoms, 3):
            raise ValueError(f"pos/x mismatch at {self.split}:{index}")

        item = Data()
        item.__num_nodes__ = n_atoms
        item.idx = index
        item.x = convert_to_single_emb(x)
        item.pos = pos
        item.y = y.reshape(1)
        item.train_mean = self.mean
        item.train_std = self.std
        item.type = "train" if self.split == "train" else self.split

        # --no-2d bypasses these tensors in the encoder. Keep minimal valid
        # placeholders so the stock collator remains usable without Floyd-
        # Warshall preprocessing on every epoch.
        item.attn_bias = torch.zeros((n_atoms + 1, n_atoms + 1), dtype=torch.float32)
        item.attn_edge_type = torch.zeros((n_atoms, n_atoms, 3), dtype=torch.long)
        item.spatial_pos = torch.zeros((n_atoms, n_atoms), dtype=torch.long)
        item.in_degree = torch.zeros(n_atoms, dtype=torch.long)
        item.out_degree = torch.zeros(n_atoms, dtype=torch.long)
        item.edge_input = torch.zeros((n_atoms, n_atoms, 1, 3), dtype=torch.long)
        return item

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_env"] = None
        return state


class PCQLMDBPreprocessedData:
    def __init__(self, dataset_path):
        with open(os.path.join(dataset_path, "metadata.json"), encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.dataset_name = "pcq400k"
        self.dataset_train = PCQLMDBDataset(
            dataset_path, "train", metadata["train_mean"], metadata["train_std"]
        )
        self.dataset_val = PCQLMDBDataset(
            dataset_path, "valid", metadata["train_mean"], metadata["train_std"]
        )
        self.dataset_test = self.dataset_val
        self.max_node = int(metadata["max_atoms"])
        self.multi_hop_max_dist = 1
        self.spatial_pos_max = 1024
        self.num_class = 1
        self.metric = "mae"
        self.metric_mode = "min"
