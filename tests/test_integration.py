"""
Integration tests for TrustFed:
  - Orchestrator full 3-client session lifecycle & auth validation.
  - 3+ non-IID bank nodes with unequal shards & disjointness (no data leakage).
  - Mid-session client dropout / straggler timeout & recovery.
  - JSON/CSV session report export endpoints.
  - Benchmark pipeline smoke run (JSON, CSV, Matplotlib plots).
"""
from __future__ import annotations

import base64
import csv
import io
import json
import time

import pytest
import torch
from fastapi import BackgroundTasks, HTTPException

from trustfed.config import FL_CONFIG, SERVER_CONFIG, DataConfig
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.models.fraud_net import build_model
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import create_all_tables, get_engine, get_session_factory
from trustfed.server.orchestrator import (
    APP_STATE,
    RegisterRequest,
    SessionStartRequest,
    UpdateRequest,
    _try_aggregate,
    export_session_report,
    get_client_metrics,
    get_global_weights,
    get_round_metrics,
    get_summary,
    health_check,
    list_clients,
    receive_update,
    register_client,
    session_status,
    start_session,
    verify_auth,
)


@pytest.fixture()
def isolated_orchestrator(tmp_path):
    """Configure an isolated SQLite DB and checkpoint dir for orchestrator tests."""
    db_file = tmp_path / "test_orchestrator.db"
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orig_db = SERVER_CONFIG.database_url
    orig_ckpt = SERVER_CONFIG.checkpoint_dir
    orig_num_clients = FL_CONFIG.num_clients
    orig_min_frac = FL_CONFIG.min_client_fraction

    SERVER_CONFIG.database_url = f"sqlite:///{db_file}"
    SERVER_CONFIG.checkpoint_dir = str(ckpt_dir)
    FL_CONFIG.num_clients = 3
    FL_CONFIG.min_client_fraction = 0.5

    import trustfed.server.database as db_mod
    db_mod._engine = get_engine(SERVER_CONFIG.database_url)
    create_all_tables(db_mod._engine)
    db_mod._SessionLocal = get_session_factory(db_mod._engine)

    # Reset APP_STATE cleanly
    APP_STATE.session_id = None
    APP_STATE.session_name = "default"
    APP_STATE.current_round = 0
    APP_STATE.latest_checkpoint = None
    APP_STATE.cumulative_epsilon = 0.0
    APP_STATE.aggregator = FedAvgAggregator()
    APP_STATE.clear_updates()
    with APP_STATE._lock:
        APP_STATE._registered_clients.clear()
        APP_STATE._dropped_clients.clear()

    yield db_mod._SessionLocal

    SERVER_CONFIG.database_url = orig_db
    SERVER_CONFIG.checkpoint_dir = orig_ckpt
    FL_CONFIG.num_clients = orig_num_clients
    FL_CONFIG.min_client_fraction = orig_min_frac


# ===========================================================================
# Non-IID Leakage & 3+ Client Scaling Tests
# ===========================================================================

class TestNonIIDIsolation:

    def test_no_data_overlap_across_three_banks(self, tmp_path):
        """Ensure client shards are strictly disjoint (no raw transaction overlap)."""
        cfg = DataConfig(
            num_samples=3000,
            fraud_ratio=0.04,
            dirichlet_alpha=0.4,
            dataset_path=str(tmp_path / "tx_3banks.parquet"),
            seed=123,
        )
        partitioner = FederatedDataPartitioner(cfg=cfg, num_clients=3)
        seen_indices: set[int] = set()
        total_assigned = 0

        assert partitioner._client_indices is not None
        for cid, idxs in enumerate(partitioner._client_indices):
            idx_set = set(idxs.tolist())
            assert len(idx_set) == len(idxs), f"Duplicate indices inside client {cid}"
            overlap = seen_indices.intersection(idx_set)
            assert not overlap, f"Data overlap detected for client {cid}: {len(overlap)} rows"
            seen_indices.update(idx_set)
            total_assigned += len(idx_set)

        assert total_assigned == len(partitioner._train_df)

        # Verify global test set is completely disjoint from training DataFrame
        global_test = partitioner.get_global_test_dataset()
        assert len(global_test) + len(partitioner._train_df) == len(partitioner._df)
        test_hashes = {tuple(row.tolist()) for row in global_test.X}

        for cid in range(3):
            train_ds, val_ds = partitioner.get_client_datasets(cid)
            assert len(train_ds) > 0 and len(val_ds) > 0
            assert train_ds.X.shape[1] == val_ds.X.shape[1]
            # Confirm zero feature-row leakage from global test into client train/val
            train_hashes = {tuple(row.tolist()) for row in train_ds.X}
            val_hashes = {tuple(row.tolist()) for row in val_ds.X}
            assert test_hashes.isdisjoint(train_hashes)
            assert test_hashes.isdisjoint(val_hashes)

    def test_three_client_weighted_fedavg_math(self):
        """Verify weighted FedAvg across 3 unequal client shards and partial subsets."""
        agg = FedAvgAggregator()
        vals_and_counts = [(1.0, 500, "bank_A"), (2.0, 300, "bank_B"), (5.0, 200, "bank_C")]
        updates = []
        for offset, n, cid in vals_and_counts:
            m = build_model()
            for p in m.parameters():
                p.data = torch.full_like(p.data, offset)
            updates.append({"state_dict": m.state_dict(), "n_samples": n, "client_id": cid})

        new_sd = agg.aggregate(updates)
        expected = 1.0 * 0.5 + 2.0 * 0.3 + 5.0 * 0.2  # 2.1
        for name, tensor in new_sd.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(tensor, torch.full_like(tensor, expected), atol=1e-4)

        # Partial subset (straggler bank_C dropped: 500 and 300 -> 0.625 and 0.375)
        partial_sd = agg.aggregate(updates[:2])
        expected_partial = 1.0 * (500 / 800) + 2.0 * (300 / 800)  # 1.375
        for name, tensor in partial_sd.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(tensor, torch.full_like(tensor, expected_partial), atol=1e-4)


# ===========================================================================
# Orchestrator Lifecycle & Dropout Integration Tests
# ===========================================================================

class TestOrchestratorLifecycle:

    def test_auth_enforcement(self):
        verify_auth(SERVER_CONFIG.api_secret)
        with pytest.raises(HTTPException) as exc_info:
            verify_auth("wrong-key")
        assert exc_info.value.status_code == 401

    def test_three_clients_and_mid_session_dropout(self, isolated_orchestrator):
        SessionLocal = isolated_orchestrator
        db = SessionLocal()
        try:
            assert health_check()["status"] == "ok"
            assert session_status(db)["status"] == "no_active_session"

            # Register 3 independent bank nodes
            for cid, name in [("bank_A", "Alpha Bank"), ("bank_B", "Beta Bank"), ("bank_C", "Gamma Bank")]:
                res = register_client(RegisterRequest(client_id=cid, name=name), db)
                assert res["client_id"] == cid

            assert len(list_clients(db)["clients"]) == 3

            # Start 3-round session
            start_res = start_session(SessionStartRequest(name="integration_3banks", num_rounds=3), db)
            assert start_res["num_rounds"] == 3

            summary = get_summary(db)
            assert summary["status"] == "running"
            assert summary["registered_clients"] == 3
            assert summary["dropped_clients"] == 0

            # Verify global weights broadcast
            gw = get_global_weights()
            assert gw["round"] == 0
            assert gw["is_training_active"] is True

            weights_b64 = base64.b64encode(build_model().get_state_bytes()).decode("utf-8")

            # Round 1: All 3 banks participate
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40), ("bank_C", 500, 0.50)]:
                r = receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=1,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.42,
                        local_accuracy=0.91,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )
                assert r["message"] == "update received"

            s1 = get_summary(db)
            assert s1["current_round"] == 1
            assert abs(s1["cumulative_epsilon"] - 0.40) < 1e-5

            # Round 2: bank_C drops out; only bank_A and bank_B respond
            round2_resps = []
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40)]:
                r = receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=2,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.35,
                        local_accuracy=0.93,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )
                round2_resps.append(r)
            assert round2_resps[0]["quorum_met"] is False  # 1/3 < 0.5
            assert round2_resps[1]["quorum_met"] is True   # 2/3 >= 0.5

            # Round 2 still awaits bank_C until straggler timeout fires
            assert get_summary(db)["current_round"] == 1
            _try_aggregate(db, time.time() - 999, timed_out=True)

            s2 = get_summary(db)
            assert s2["current_round"] == 2
            assert s2["registered_clients"] == 2
            assert s2["dropped_clients"] == 1
            assert s2["dropped_client_ids"] == ["bank_C"]

            # Round 3: Remaining 2 active clients complete immediately without stalling
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40)]:
                receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=3,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.31,
                        local_accuracy=0.94,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )

            s3 = get_summary(db)
            assert s3["current_round"] == 3
            assert s3["status"] == "completed"
            assert s3["latest_checkpoint"] is not None

            rounds = get_round_metrics(db)["rounds"]
            assert [r["clients"] for r in rounds] == [3, 2, 2]
            assert len(get_client_metrics(db)["clients"]) == 7

            # Verify JSON & CSV report export
            exp_json = export_session_report(format="json", db=db)
            payload = json.loads(exp_json.body.decode("utf-8"))
            assert len(payload["rounds"]) == 3
            assert len(payload["client_updates"]) == 7

            exp_csv = export_session_report(format="csv", db=db)
            rows = list(csv.reader(io.StringIO(exp_csv.body.decode("utf-8"))))
            assert len(rows) == 4  # header + 3 rounds
        finally:
            db.close()


# ===========================================================================
# Benchmark Pipeline Smoke Test
# ===========================================================================

class TestBenchmarkPipeline:

    def test_compare_baselines_exports_artifacts(self, tmp_path):
        """Verify compare_baselines produces JSON, CSVs, and PNG charts."""
        from trustfed.benchmarks.compare_baselines import run_all_benchmarks

        out_dir = tmp_path / "bench_out"
        small_cfg = DataConfig(
            num_samples=1500,
            fraud_ratio=0.05,
            dirichlet_alpha=0.5,
            dataset_path=str(tmp_path / "bench_tx.parquet"),
            seed=42,
        )
        results = run_all_benchmarks(
            num_rounds=2,
            local_epochs=1,
            num_clients=3,
            out_dir=out_dir,
            data_cfg=small_cfg,
        )

        assert "centralised" in results
        assert "fl_no_dp" in results
        assert "fl_dp_moderate" in results
        assert results["fl_dp_moderate"]["cumulative_epsilon"] > 0.0
        assert results["fl_dp_strong"]["cumulative_epsilon"] < results["fl_dp_low_noise"]["cumulative_epsilon"]

        assert (out_dir / "baseline_comparison.json").exists()
        assert (out_dir / "baseline_comparison.csv").exists()
        assert (out_dir / "round_metrics.csv").exists()
        assert (out_dir / "accuracy_f1_rounds.png").exists()
        assert (out_dir / "privacy_utility_tradeoff.png").exists()
