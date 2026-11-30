"""
Non-IID financial transaction dataset loader & partitioner.

Generates a synthetic credit-card-style fraud dataset (similar to Kaggle's
creditcard.csv schema) and partitions it across simulated bank nodes using a
Dirichlet distribution to emulate realistic non-IID splits with class imbalance.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Optional
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from trustfed.config import DATA_CONFIG, FL_CONFIG, MODEL_CONFIG, DataConfig


# ---------------------------------------------------------------------------
# Synthetic dataset generator
# ---------------------------------------------------------------------------

def generate_synthetic_transactions(
    num_samples: int,
    fraud_ratio: float,
    seed: int,
    input_dim: int = 30,
) -> pd.DataFrame:
    """
    Generate a realistic, non-trivially separable tabular fraud dataset.

    Unlike linearly separable toy Gaussians, most features are shared
    background noise while only a small subset carries multi-modal fraud
    signals with overlapping distributions and moderate boundary noise,
    yielding realistic precision/recall/F1 trade-offs under class imbalance.

    Parameters
    ----------
    num_samples  : Total number of transactions.
    fraud_ratio  : Fraction of fraudulent transactions.
    seed         : Random seed.
    input_dim    : Number of feature columns (excluding label).

    Returns
    -------
    pd.DataFrame with columns [V1 … V(input_dim-1), Amount, Class]
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(num_samples * fraud_ratio))
    n_legit = num_samples - n_fraud

    n_vx = input_dim - 1
    feature_cols = [f"V{i}" for i in range(1, input_dim)]  # V1 … V(input_dim-1)

    # Legitimate transactions — standard normal with slight heavy-tail variance
    legit_features = rng.normal(loc=0.0, scale=1.0, size=(n_legit, n_vx))

    # Multi-modal fraud patterns across a sparse subset of signal features
    # (remaining features act as overlapping uninformative background covariates)
    fraud_features = rng.normal(loc=0.0, scale=1.05, size=(n_fraud, n_vx))
    n_signal = min(10, n_vx)
    n_modes = 3
    mode_assignments = rng.integers(0, n_modes, size=n_fraud)
    for mode_id in range(n_modes):
        mask = mode_assignments == mode_id
        if not np.any(mask):
            continue
        shift = np.zeros(n_signal)
        active_dims = rng.choice(n_signal, size=min(4, n_signal), replace=False)
        shift[active_dims] = rng.choice([-1.0, 1.0], size=len(active_dims)) * rng.uniform(
            1.1, 1.5, size=len(active_dims)
        )
        fraud_features[mask, :n_signal] += shift

    features = np.vstack([legit_features, fraud_features])
    labels = np.array([0] * n_legit + [1] * n_fraud, dtype=int)

    # Subtle label boundary noise (~0.3%) so Bayes-optimal accuracy < 1.0
    flip_mask = rng.random(num_samples) < 0.003
    labels[flip_mask] = 1 - labels[flip_mask]

    # Overlapping log-normal Amount distributions
    legit_amounts = rng.lognormal(mean=3.4, sigma=1.45, size=n_legit)
    fraud_amounts = rng.lognormal(mean=4.1, sigma=1.55, size=n_fraud)
    amounts = np.concatenate([legit_amounts, fraud_amounts])

    # Shuffle consistently
    idx = rng.permutation(num_samples)
    features = features[idx]
    labels = labels[idx]
    amounts = amounts[idx]

    df = pd.DataFrame(features, columns=feature_cols)
    df["Amount"] = amounts
    df["Class"] = labels
    return df


# ---------------------------------------------------------------------------
# Non-IID Dirichlet partitioner
# ---------------------------------------------------------------------------

def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
) -> list[np.ndarray]:
    """
    Partition sample indices across clients using a Dirichlet distribution.

    Low α (e.g. 0.1) → highly non-IID; α → ∞ → IID.

    Returns
    -------
    List of index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_idx = np.where(labels == cls)[0].tolist()
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        # Distribute indices proportionally
        splits = (proportions * len(cls_idx)).astype(int)
        # Fix rounding errors
        splits[-1] = len(cls_idx) - splits[:-1].sum()
        start = 0
        for client_id, count in enumerate(splits):
            client_indices[client_id].extend(cls_idx[start : start + count])
            start += count

    return [np.array(idxs) for idxs in client_indices]


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class TransactionDataset(Dataset):
    """
    PyTorch Dataset wrapping a pandas DataFrame of transactions.

    Parameters
    ----------
    df      : DataFrame with feature columns + 'Class'.
    scaler  : Fitted sklearn StandardScaler (optional — fits in-place if None).
    fit_scaler : If True, fit a new scaler on this subset.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        scaler: Optional[StandardScaler] = None,
        fit_scaler: bool = False,
    ) -> None:
        self.feature_cols = [c for c in df.columns if c != "Class"]
        X = df[self.feature_cols].values.astype(np.float32)
        y = df["Class"].values.astype(np.float32)

        if fit_scaler or scaler is None:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)
        else:
            self.scaler = scaler
            X = self.scaler.transform(X)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    def class_counts(self) -> dict[int, int]:
        """Return {label: count} mapping."""
        unique, counts = torch.unique(self.y, return_counts=True)
        return {int(u.item()): int(c.item()) for u, c in zip(unique, counts)}

    def pos_weight(self) -> torch.Tensor:
        """
        Compute tempered BCE pos_weight = min(12.0, sqrt(n_neg / n_pos))
        to address class imbalance without over-predicting false positives.
        """
        counts = self.class_counts()
        n_neg = counts.get(0, 0)
        n_pos = counts.get(1, 0)
        if n_pos == 0 or n_neg == 0:
            return torch.tensor(1.0, dtype=torch.float32)
        ratio = min(12.0, max(1.0, (n_neg / n_pos) ** 0.5))
        return torch.tensor(ratio, dtype=torch.float32)

    def weighted_sampler(self) -> WeightedRandomSampler:
        """Return a sampler that oversamples the minority class."""
        counts = self.class_counts()
        weights = {cls: 1.0 / (count + 1e-6) for cls, count in counts.items()}
        sample_weights = torch.tensor(
            [weights[int(label.item())] for label in self.y],
            dtype=torch.float64,
        )
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )


# ---------------------------------------------------------------------------
# High-level partitioner API
# ---------------------------------------------------------------------------

class FederatedDataPartitioner:
    """
    Loads (or generates) the transaction dataset and partitions it
    across `num_clients` bank nodes with non-IID Dirichlet splits.

    Usage
    -----
    >>> partitioner = FederatedDataPartitioner()
    >>> train_ds, test_ds = partitioner.get_client_datasets(client_id=0)
    >>> global_test = partitioner.get_global_test_dataset()
    """

    def __init__(
        self,
        cfg: Optional[DataConfig] = None,
        num_clients: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or DATA_CONFIG
        self.num_clients = num_clients if num_clients is not None else FL_CONFIG.num_clients
        self._df: Optional[pd.DataFrame] = None
        self._client_indices: Optional[list[np.ndarray]] = None
        self._train_df: Optional[pd.DataFrame] = None
        self._test_df: Optional[pd.DataFrame] = None
        self._global_scaler: Optional[StandardScaler] = None
        self._setup()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        path = Path(self.cfg.dataset_path)
        if path.exists():
            self._df = pd.read_parquet(path)
        else:
            self._df = generate_synthetic_transactions(
                num_samples=self.cfg.num_samples,
                fraud_ratio=self.cfg.fraud_ratio,
                seed=self.cfg.seed,
                input_dim=MODEL_CONFIG.input_dim,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            self._df.to_parquet(path, index=False)

        # Train / test global split
        n_test = int(len(self._df) * self.cfg.test_fraction)
        rng = np.random.default_rng(self.cfg.seed)
        test_idx = rng.choice(len(self._df), size=n_test, replace=False)
        train_idx = np.setdiff1d(np.arange(len(self._df)), test_idx)

        self._train_df = self._df.iloc[train_idx].reset_index(drop=True)
        self._test_df = self._df.iloc[test_idx].reset_index(drop=True)

        # Fit global scaler on training set (feature columns only)
        feature_cols = [c for c in self._train_df.columns if c != "Class"]
        self._global_scaler = StandardScaler()
        self._global_scaler.fit(self._train_df[feature_cols].values)

        # Dirichlet partition of training indices
        labels = self._train_df["Class"].values
        self._client_indices = dirichlet_partition(
            labels=labels,
            num_clients=self.num_clients,
            alpha=self.cfg.dirichlet_alpha,
            seed=self.cfg.seed,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_client_datasets(
        self, client_id: int
    ) -> tuple[TransactionDataset, TransactionDataset]:
        """
        Return (train_dataset, local_val_dataset) for a given client.

        A small 20% local validation split is carved from the client's shard.
        """
        assert self._client_indices is not None
        assert self._train_df is not None

        indices = self._client_indices[client_id]
        client_df = self._train_df.iloc[indices].reset_index(drop=True)

        n_val = min(max(1, len(client_df) - 1), max(1, int(len(client_df) * 0.2)))
        rng = np.random.default_rng(self.cfg.seed + client_id)
        val_idx = rng.choice(len(client_df), size=n_val, replace=False)
        train_idx = np.setdiff1d(np.arange(len(client_df)), val_idx)

        train_ds = TransactionDataset(
            client_df.iloc[train_idx], scaler=self._global_scaler
        )
        val_ds = TransactionDataset(
            client_df.iloc[val_idx], scaler=self._global_scaler
        )
        return train_ds, val_ds

    def get_global_test_dataset(self) -> TransactionDataset:
        """Return the held-out global test dataset (server-side evaluation)."""
        assert self._test_df is not None
        return TransactionDataset(self._test_df, scaler=self._global_scaler)

    def get_dataloader(
        self,
        dataset: TransactionDataset,
        batch_size: int = 64,
        use_weighted_sampler: bool = True,
        shuffle: bool = False,
    ) -> DataLoader:
        """Wrap a TransactionDataset in a DataLoader."""
        sampler = dataset.weighted_sampler() if use_weighted_sampler else None
        drop_last = len(dataset) > batch_size and (len(dataset) % batch_size == 1)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
            drop_last=drop_last,
            num_workers=0,
            pin_memory=False,
        )

    def client_data_summary(self) -> list[dict]:
        """Return a list of per-client data statistics."""
        assert self._client_indices is not None
        assert self._train_df is not None
        summary = []
        for cid, indices in enumerate(self._client_indices):
            df = self._train_df.iloc[indices]
            counts = df["Class"].value_counts().to_dict()
            summary.append(
                {
                    "client_id": cid,
                    "total_samples": len(indices),
                    "legit": counts.get(0, 0),
                    "fraud": counts.get(1, 0),
                    "fraud_ratio": counts.get(1, 0) / max(len(indices), 1),
                }
            )
        return summary
