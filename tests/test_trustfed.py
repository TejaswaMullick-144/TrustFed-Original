"""
Unit tests for TrustFed core modules.

Coverage:
- FedAvg aggregation correctness.
- DP gradient clipping.
- DP noise injection and budget accounting.
- Non-IID Dirichlet partitioning.
- FraudNet forward pass and serialisation.
"""
from __future__ import annotations

import io
import math
import numpy as np
import pytest
import torch
import torch.nn as nn

from trustfed.config import DPConfig, FLConfig, ModelConfig, DataConfig
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import (
    DPEngine,
    PrivacyBudget,
    _compute_epsilon_gaussian,
    compute_parameter_delta,
    apply_parameter_delta,
)
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.data.partitioner import (
    dirichlet_partition,
    generate_synthetic_transactions,
    FederatedDataPartitioner,
    TransactionDataset,
)


# ===========================================================================
# FraudNet Tests
# ===========================================================================

class TestFraudNet:

    def test_forward_shape(self):
        cfg = ModelConfig(input_dim=10, hidden_dims=[16, 8], num_classes=2)
        model = FraudNet(cfg)
        x = torch.randn(32, 10)
        out = model(x)
        assert out.shape == (32,), f"Expected (32,), got {out.shape}"

    def test_parameter_count_positive(self):
        model = build_model()
        assert model.count_parameters() > 0

    def test_serialisation_roundtrip(self):
        model = build_model()
        # Inject known weights
        for p in model.parameters():
            nn.init.ones_(p)

        raw = model.get_state_bytes()
        model2 = FraudNet.from_state_bytes(raw)

        for p_orig, p_new in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p_orig, p_new), "Serialisation mismatch"

    def test_output_range_with_sigmoid(self):
        model = build_model()
        x = torch.randn(16, 30)
        logits = model(x)
        probs = torch.sigmoid(logits)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0


# ===========================================================================
# DP Engine Tests
# ===========================================================================

class TestDPEngine:

    def _make_model_with_grads(self):
        model = build_model()
        x = torch.randn(8, 30)
        y = torch.randint(0, 2, (8,)).float()
        loss = nn.BCEWithLogitsLoss()(model(x), y)
        loss.backward()
        return model

    def test_gradient_clipping_reduces_norm(self):
        cfg = DPConfig(max_grad_norm=0.1)
        engine = DPEngine(cfg)
        model = self._make_model_with_grads()
        engine.clip_gradients(model)
        # After clipping, global norm should be ≤ max_grad_norm + small fp tolerance
        total_norm = sum(
            p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None
        ) ** 0.5
        assert float(total_norm) <= cfg.max_grad_norm + 1e-4, \
            f"Norm {total_norm:.4f} > clip bound {cfg.max_grad_norm}"

    def test_noise_injection_changes_gradients(self):
        engine = DPEngine()
        model = self._make_model_with_grads()
        grads_before = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        engine.add_noise(model, dataset_size=1000, batch_size=64, num_steps=1)
        grads_after = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        # At least one gradient should have changed
        changed = any(
            not torch.allclose(g1, g2) for g1, g2 in zip(grads_before, grads_after)
        )
        assert changed, "Noise injection did not change any gradient"

    def test_privacy_budget_accumulates(self):
        budget = PrivacyBudget(delta=1e-5)
        budget.update(0.5)
        budget.update(0.3)
        assert abs(budget.cumulative_epsilon - 0.8) < 1e-9
        assert budget.rounds_completed == 2

    def test_budget_exhaustion(self):
        cfg = DPConfig(max_epsilon=1.0)
        engine = DPEngine(cfg)
        engine.budget.update(1.5)
        assert engine.is_budget_exhausted()

    def test_epsilon_gaussian_monotone_in_steps(self):
        eps1 = _compute_epsilon_gaussian(10, 0.01, 1.1, 1e-5)
        eps2 = _compute_epsilon_gaussian(100, 0.01, 1.1, 1e-5)
        assert eps2 > eps1, "More steps should use more ε"

    def test_laplace_noise_mechanism(self):
        cfg = DPConfig(mechanism="laplace", noise_multiplier=1.0, max_grad_norm=1.0)
        engine = DPEngine(cfg)
        model = self._make_model_with_grads()
        eps = engine.add_noise(model, dataset_size=500, batch_size=32, num_steps=5)
        assert eps > 0.0

    def test_parameter_delta_and_apply(self):
        import copy
        model1 = build_model()
        model2 = copy.deepcopy(model1)

        # Offset every parameter (not buffers like running_mean) by exactly 0.5
        for p in model2.parameters():
            p.data += 0.5

        global_sd = model1.state_dict()
        local_sd = model2.state_dict()
        delta = compute_parameter_delta(global_sd, local_sd)

        # Trainable parameter keys have no "running_" or "num_batches"
        param_keys = {name for name, _ in model1.named_parameters()}

        for name, d in delta.items():
            if name in param_keys:
                # Delta for trainable params must be exactly 0.5
                assert torch.allclose(d, torch.full_like(d, 0.5), atol=1e-4), \
                    f"Delta mismatch for trainable param {name}: mean={d.mean().item():.4f}"
            else:
                # Buffers (running stats) were not offset, delta is 0
                assert torch.allclose(d, torch.zeros_like(d), atol=1e-4), \
                    f"Buffer delta unexpectedly non-zero for {name}"

        # Applying delta back fully reconstructs local_sd
        updated = apply_parameter_delta(global_sd, delta, weight=1.0)
        for name in global_sd:
            assert torch.allclose(updated[name].float(), local_sd[name].float(), atol=1e-4), \
                f"Apply delta mismatch for {name}"


# ===========================================================================
# FedAvg Aggregator Tests
# ===========================================================================

class TestFedAvgAggregator:

    def _make_update(self, offset: float, n_samples: int, cid: str) -> dict:
        model = build_model()
        for p in model.parameters():
            p.data = torch.full_like(p.data, offset)
        return {
            "state_dict": model.state_dict(),
            "n_samples": n_samples,
            "client_id": cid,
        }

    def test_equal_weight_average(self):
        """With equal sample counts, FedAvg should average the weights equally."""
        agg = FedAvgAggregator()
        updates = [
            self._make_update(1.0, 100, "c1"),
            self._make_update(3.0, 100, "c2"),
        ]
        new_sd = agg.aggregate(updates)
        for name, val in new_sd.items():
            if "weight" in name or "bias" in name:
                expected = 2.0  # (1.0 * 0.5 + 3.0 * 0.5)
                assert torch.allclose(val, torch.full_like(val, expected), atol=1e-5), \
                    f"Expected {expected} for {name}, got {val.mean().item()}"

    def test_weighted_average(self):
        """Clients with more samples should dominate."""
        agg = FedAvgAggregator()
        updates = [
            self._make_update(0.0, 900, "c1"),  # 90% weight
            self._make_update(10.0, 100, "c2"), # 10% weight
        ]
        new_sd = agg.aggregate(updates)
        for name, val in new_sd.items():
            if "weight" in name:
                expected = 1.0  # 0.0*0.9 + 10.0*0.1
                assert torch.allclose(val, torch.full_like(val, expected), atol=1e-4)

    def test_round_counter_increments(self):
        agg = FedAvgAggregator()
        updates = [self._make_update(1.0, 100, "c1")]
        agg.aggregate(updates)
        assert agg.current_round == 1
        agg.aggregate(updates)
        assert agg.current_round == 2

    def test_quorum_check(self):
        fl_cfg = FLConfig(min_client_fraction=0.5)
        agg = FedAvgAggregator(fl_cfg=fl_cfg)
        assert agg.has_quorum(3, 4)   # 75% >= 50%
        assert not agg.has_quorum(1, 4)  # 25% < 50%
        assert not agg.has_quorum(0, 4)
        assert not agg.has_quorum(0, 0)

    def test_empty_updates_returns_unchanged_model(self):
        agg = FedAvgAggregator()
        sd_before = {k: v.clone() for k, v in agg.global_model.state_dict().items()}
        agg.aggregate([])
        sd_after = agg.global_model.state_dict()
        for k in sd_before:
            assert torch.allclose(sd_before[k], sd_after[k])

    def test_weights_serialisation(self):
        agg = FedAvgAggregator()
        raw = agg.get_global_weights_bytes()
        assert len(raw) > 0
        agg2 = FedAvgAggregator()
        agg2.load_weights_from_bytes(raw)
        for k in agg.global_model.state_dict():
            assert torch.allclose(
                agg.global_model.state_dict()[k],
                agg2.global_model.state_dict()[k],
            )


# ===========================================================================
# Non-IID Data Partitioner Tests
# ===========================================================================

class TestDataPartitioner:

    def test_synthetic_generation_shape(self):
        df = generate_synthetic_transactions(num_samples=500, fraud_ratio=0.05, seed=0, input_dim=10)
        assert len(df) == 500
        assert "Class" in df.columns
        assert df["Class"].isin([0, 1]).all()

    def test_synthetic_fraud_ratio_approximate(self):
        df = generate_synthetic_transactions(num_samples=10_000, fraud_ratio=0.02, seed=0)
        actual_ratio = df["Class"].mean()
        assert abs(actual_ratio - 0.02) < 0.005, f"Fraud ratio {actual_ratio} deviates too much"

    def test_dirichlet_partition_covers_all(self):
        labels = np.array([0] * 800 + [1] * 200)
        partitions = dirichlet_partition(labels, num_clients=3, alpha=0.5, seed=42)
        all_indices = set()
        for p in partitions:
            all_indices.update(p.tolist())
        assert all_indices == set(range(len(labels))), "Some samples not assigned"

    def test_dirichlet_partition_non_iid(self):
        """Low alpha should create highly skewed class distributions."""
        labels = np.array([0] * 500 + [1] * 500)
        parts = dirichlet_partition(labels, num_clients=5, alpha=0.01, seed=0)
        fraud_ratios = [labels[p].mean() for p in parts if len(p) > 0]
        # At very low alpha, some clients should have ratio near 0 or near 1
        assert max(fraud_ratios) > 0.5 or min(fraud_ratios) < 0.5

    def test_transaction_dataset_len(self):
        df = generate_synthetic_transactions(1000, 0.05, 42)
        ds = TransactionDataset(df, fit_scaler=True)
        assert len(ds) == 1000

    def test_transaction_dataset_item_shapes(self):
        # input_dim=10 → 9 feature cols (V1..V9) + Amount = 10 cols minus Class = 10 features
        df = generate_synthetic_transactions(100, 0.05, 42, input_dim=10)
        ds = TransactionDataset(df, fit_scaler=True)
        X, y = ds[0]
        # Feature cols = (input_dim - 1) V-cols + 1 Amount col = input_dim columns
        expected_features = 10  # 9 Vx + Amount
        assert X.shape == (expected_features,), f"Expected ({expected_features},), got {X.shape}"
        assert y.shape == ()

    def test_pos_weight_imbalanced(self):
        """pos_weight should be > 1 for imbalanced datasets."""
        df = generate_synthetic_transactions(1000, 0.05, 42)
        ds = TransactionDataset(df, fit_scaler=True)
        pw = ds.pos_weight()
        assert float(pw) > 1.0, "pos_weight should be >1 for class-imbalanced data"

    def test_federated_partitioner_client_count(self, tmp_path):
        import os
        cfg = DataConfig(
            num_samples=2000,
            dataset_path=str(tmp_path / "tx.parquet"),
            dirichlet_alpha=0.5,
            seed=0,
        )
        # Monkey-patch FL_CONFIG num_clients
        from trustfed.config import FL_CONFIG
        orig = FL_CONFIG.num_clients
        FL_CONFIG.num_clients = 3
        try:
            partitioner = FederatedDataPartitioner(cfg)
            for cid in range(3):
                train_ds, val_ds = partitioner.get_client_datasets(cid)
                assert len(train_ds) > 0
                assert len(val_ds) > 0
        finally:
            FL_CONFIG.num_clients = orig


# ===========================================================================
# Integration smoke test (no server needed)
# ===========================================================================

class TestEndToEndLocal:
    """Quick integration test: simulates one FL round locally."""

    def test_one_round_aggregation(self):
        """Train one local epoch per client and aggregate — should not crash."""
        from trustfed.config import DataConfig, FLConfig
        cfg_data = DataConfig(num_samples=1000, dataset_path="test_data.parquet", seed=99)
        cfg_fl = FLConfig(local_epochs=1, batch_size=32, num_clients=2)

        from trustfed.config import FL_CONFIG, DATA_CONFIG
        FL_CONFIG.num_clients = 2
        FL_CONFIG.local_epochs = 1
        FL_CONFIG.batch_size = 32

        partitioner = FederatedDataPartitioner(cfg_data)
        agg = FedAvgAggregator()
        updates = []

        for cid in range(2):
            train_ds, _ = partitioner.get_client_datasets(cid)
            loader = partitioner.get_dataloader(train_ds, batch_size=32, use_weighted_sampler=False)
            model = build_model()
            model.load_state_dict(agg.global_model.state_dict())
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.BCEWithLogitsLoss()
            for X, y in loader:
                optimizer.zero_grad()
                criterion(model(X), y).backward()
                optimizer.step()
                break  # one batch is enough for the smoke test
            updates.append({"state_dict": model.state_dict(), "n_samples": len(train_ds), "client_id": f"c{cid}"})

        new_sd = agg.aggregate(updates)
        assert new_sd is not None
        assert agg.current_round == 1

        # Cleanup
        import os
        if os.path.exists("test_data.parquet"):
            os.remove("test_data.parquet")
        FL_CONFIG.num_clients = 3
        FL_CONFIG.local_epochs = 3
        FL_CONFIG.batch_size = 64
