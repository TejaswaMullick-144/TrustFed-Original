"""
Baseline comparison & privacy-utility benchmarking for TrustFed.

Evaluates and compares side-by-side on the held-out global test set:
  1. Centralised Training (pooled data upper bound, no federation, no DP).
  2. Standard Federated Learning (FedAvg, no DP).
  3. TrustFed (FedAvg + Local DP) across multiple noise multipliers (σ)
     at fixed δ = 1e-5:
       - Low noise / higher ε   (σ = 0.6)
       - Moderate privacy       (σ = 1.1)
       - Strong privacy / low ε (σ = 2.0)

Privacy accounting matches ``trustfed.privacy.dp_engine.DPEngine`` exactly:
per-round ε is computed from the analytic Gaussian mechanism composition
bound over ``T = num_steps`` local steps and sequentially composed across
federated rounds.

Artifacts written to ``artifacts/benchmarks/``:
  - baseline_comparison.json
  - baseline_comparison.csv
  - round_metrics.csv
  - accuracy_f1_rounds.png
  - privacy_utility_tradeoff.png

Usage
-----
    python -m trustfed.benchmarks.compare_baselines
    python -m trustfed.benchmarks.compare_baselines --rounds 10 --num-clients 3
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import Adam
from torch.utils.data import ConcatDataset, DataLoader

from trustfed.config import DATA_CONFIG, DP_CONFIG, FL_CONFIG, DPConfig
from trustfed.data.partitioner import FederatedDataPartitioner, TransactionDataset
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import DPEngine
from trustfed.server.aggregator import FedAvgAggregator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ARTIFACTS_DIR = Path("artifacts/benchmarks")


# ---------------------------------------------------------------------------
# Reproducibility & evaluation
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model: FraudNet, dataset: TransactionDataset) -> dict[str, float]:
    """Compute Loss, Accuracy, Precision, Recall, F1, and ROC-AUC on ``dataset``."""
    model.eval()
    all_logits: list[float] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for start in range(0, len(dataset), 512):
            X = dataset.X[start : start + 512]
            y = dataset.y[start : start + 512]
            logits = model(X)
            all_logits.extend(logits.tolist())
            all_labels.extend(y.int().tolist())

    logits_t = torch.tensor(all_logits)
    labels_np = np.array(all_labels)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits_t, torch.tensor(labels_np, dtype=torch.float32)
    ).item()
    probs = torch.sigmoid(logits_t).numpy()
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "loss": round(loss, 6),
        "accuracy": round(accuracy_score(labels_np, preds), 6),
        "precision": round(precision_score(labels_np, preds, zero_division=0), 6),
        "recall": round(recall_score(labels_np, preds, zero_division=0), 6),
        "f1": round(f1_score(labels_np, preds, zero_division=0), 6),
    }
    try:
        metrics["auc_roc"] = round(roc_auc_score(labels_np, probs), 6)
    except Exception:
        metrics["auc_roc"] = 0.0
    return metrics


# ---------------------------------------------------------------------------
# 1. Centralised baseline
# ---------------------------------------------------------------------------

def run_centralised(
    partitioner: FederatedDataPartitioner,
    num_epochs: int = 10,
    num_clients: Optional[int] = None,
    seed: int = DATA_CONFIG.seed,
) -> dict:
    """Train on all clients' training data pooled together (no federation, no DP)."""
    _set_seed(seed)
    n_clients = num_clients or partitioner.num_clients
    logger.info("=== Centralised Baseline (pooled %d shards) ===", n_clients)

    all_train_datasets: list[TransactionDataset] = []
    total_neg = 0
    total_pos = 0
    for cid in range(n_clients):
        train_ds, _ = partitioner.get_client_datasets(cid)
        all_train_datasets.append(train_ds)
        counts = train_ds.class_counts()
        total_neg += counts.get(0, 0)
        total_pos += counts.get(1, 0)

    combined = ConcatDataset(all_train_datasets)
    drop_last = len(combined) > FL_CONFIG.batch_size and (len(combined) % FL_CONFIG.batch_size == 1)
    loader = DataLoader(combined, batch_size=FL_CONFIG.batch_size, shuffle=True, drop_last=drop_last)

    model = build_model()
    pos_weight = torch.tensor(
        min(12.0, max(1.0, (max(total_neg, 1) / max(total_pos, 1)) ** 0.5)),
        dtype=torch.float32,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=FL_CONFIG.learning_rate)
    test_ds = partitioner.get_global_test_dataset()

    epoch_history: list[dict] = []
    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        ep_start = time.time()
        model.train()
        for X_batch, y_batch in loader:
            if X_batch.size(0) < 2:
                continue
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        metrics = evaluate(model, test_ds)
        metrics["round"] = epoch
        metrics["cumulative_epsilon"] = 0.0
        metrics["round_time_s"] = round(time.time() - ep_start, 3)
        epoch_history.append(metrics)
        logger.info(
            "  Epoch %2d/%d — loss=%.4f acc=%.4f f1=%.4f auc=%.4f",
            epoch, num_epochs, metrics["loss"], metrics["accuracy"],
            metrics["f1"], metrics["auc_roc"],
        )

    duration = time.time() - t0
    final = epoch_history[-1].copy()
    final["label"] = "Centralised (Pooled)"
    final["training_time_s"] = round(duration, 2)
    final["privacy"] = "none"
    final["noise_multiplier"] = 0.0
    final["delta"] = 0.0
    final["all_rounds"] = epoch_history
    return final


# ---------------------------------------------------------------------------
# 2. Federated Learning (with optional Local DP)
# ---------------------------------------------------------------------------

def run_federated(
    partitioner: FederatedDataPartitioner,
    num_rounds: int = FL_CONFIG.num_rounds,
    local_epochs: int = FL_CONFIG.local_epochs,
    num_clients: Optional[int] = None,
    with_dp: bool = False,
    noise_multiplier: float = DP_CONFIG.noise_multiplier,
    label: Optional[str] = None,
    seed: int = DATA_CONFIG.seed,
) -> dict:
    """
    Simulate federated training locally across non-IID client shards.

    When ``with_dp=True``, applies per-step gradient clipping + calibrated
    Gaussian noise locally at each bank node and tracks cumulative ε via
    ``DPEngine.compute_round_epsilon`` + sequential composition.
    """
    _set_seed(seed)
    n_clients = num_clients or partitioner.num_clients
    run_label = label or (f"TrustFed (FL+DP, σ={noise_multiplier})" if with_dp else "FL (FedAvg, no DP)")
    logger.info("=== %s ===", run_label)

    dp_cfg = DPConfig(
        max_grad_norm=DP_CONFIG.max_grad_norm,
        noise_multiplier=noise_multiplier,
        delta=DP_CONFIG.delta,
        max_epsilon=1e6,  # Never abort benchmark early so full curve is measured
        mechanism=DP_CONFIG.mechanism,
    )

    aggregator = FedAvgAggregator()
    dp_engines = [DPEngine(dp_cfg) for _ in range(n_clients)] if with_dp else None
    test_ds = partitioner.get_global_test_dataset()

    client_data = []
    for cid in range(n_clients):
        train_ds, _ = partitioner.get_client_datasets(cid)
        loader = partitioner.get_dataloader(
            train_ds,
            batch_size=FL_CONFIG.batch_size,
            use_weighted_sampler=False,
            shuffle=True,
        )
        client_data.append((train_ds, loader))

    round_metrics: list[dict] = []
    total_eps = 0.0
    t0 = time.time()

    for rnd in range(1, num_rounds + 1):
        rnd_start = time.time()
        global_weights_bytes = aggregator.get_global_weights_bytes()

        client_updates = []
        round_epsilons = []

        for cid in range(n_clients):
            train_ds, loader = client_data[cid]
            buf = io.BytesIO(global_weights_bytes)
            sd = torch.load(buf, map_location="cpu", weights_only=True)
            local_model = build_model()
            local_model.load_state_dict(sd)

            pos_weight = train_ds.pos_weight()
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = Adam(local_model.parameters(), lr=FL_CONFIG.learning_rate)

            num_steps = 0
            local_model.train()
            for _ in range(local_epochs):
                for X_batch, y_batch in loader:
                    if X_batch.size(0) < 2:
                        continue
                    optimizer.zero_grad()
                    loss = criterion(local_model(X_batch), y_batch)
                    loss.backward()

                    if with_dp and dp_engines:
                        dp_engines[cid].clip_gradients(local_model)
                        dp_engines[cid].add_noise(local_model, batch_size=len(X_batch))

                    optimizer.step()
                    num_steps += 1

            if with_dp and dp_engines:
                eps_round = dp_engines[cid].compute_round_epsilon(
                    dataset_size=len(train_ds),
                    batch_size=FL_CONFIG.batch_size,
                    num_steps=num_steps,
                )
                dp_engines[cid].record_round(eps_round)
                round_epsilons.append(eps_round)

            client_updates.append({
                "state_dict": local_model.state_dict(),
                "n_samples": len(train_ds),
                "client_id": f"bank_{chr(65 + cid)}",
            })

        aggregator.aggregate(client_updates)
        if with_dp and round_epsilons:
            total_eps += float(np.mean(round_epsilons))

        metrics = evaluate(aggregator.global_model, test_ds)
        metrics["round"] = rnd
        metrics["cumulative_epsilon"] = round(total_eps, 6)
        metrics["round_time_s"] = round(time.time() - rnd_start, 3)
        round_metrics.append(metrics)
        logger.info(
            "  Round %2d/%d — loss=%.4f acc=%.4f f1=%.4f auc=%.4f ε=%.4f (%.2fs)",
            rnd, num_rounds, metrics["loss"], metrics["accuracy"],
            metrics["f1"], metrics["auc_roc"], total_eps, metrics["round_time_s"],
        )

    duration = time.time() - t0
    final = round_metrics[-1].copy()
    final["label"] = run_label
    final["training_time_s"] = round(duration, 2)
    final["privacy"] = f"Local DP ({DP_CONFIG.mechanism}, σ={noise_multiplier})" if with_dp else "none"
    final["noise_multiplier"] = noise_multiplier if with_dp else 0.0
    final["delta"] = DP_CONFIG.delta if with_dp else 0.0
    final["all_rounds"] = round_metrics
    return final


# ---------------------------------------------------------------------------
# Artifact export (CSV + Matplotlib plots)
# ---------------------------------------------------------------------------

def export_csv_reports(results: dict, out_dir: Path) -> None:
    """Export baseline_comparison.csv and round_metrics.csv to ``out_dir``."""
    summary_path = out_dir / "baseline_comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "key", "method", "privacy", "noise_multiplier", "delta",
            "loss", "accuracy", "precision", "recall", "f1", "auc_roc",
            "cumulative_epsilon", "training_time_s",
        ])
        for key, r in results.items():
            if key == "metadata":
                continue
            writer.writerow([
                key, r["label"], r["privacy"], r["noise_multiplier"], r["delta"],
                r["loss"], r["accuracy"], r["precision"], r["recall"],
                r["f1"], r["auc_roc"], r.get("cumulative_epsilon", 0.0),
                r["training_time_s"],
            ])

    rounds_path = out_dir / "round_metrics.csv"
    with rounds_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "key", "method", "round", "loss", "accuracy", "precision",
            "recall", "f1", "auc_roc", "cumulative_epsilon", "round_time_s",
        ])
        for key, r in results.items():
            if key == "metadata":
                continue
            for rm in r.get("all_rounds", []):
                writer.writerow([
                    key, r["label"], rm["round"], rm["loss"], rm["accuracy"],
                    rm["precision"], rm["recall"], rm["f1"], rm["auc_roc"],
                    rm["cumulative_epsilon"], rm["round_time_s"],
                ])


def generate_plots(results: dict, out_dir: Path) -> list[str]:
    """Generate publication-ready Matplotlib comparison figures."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot generation.")
        return []

    saved_plots: list[str] = []
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "ggplot")

    # 1. Accuracy / F1 / Loss vs Rounds
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    plot_keys = [k for k in results if k != "metadata"]
    colors = ["#2b8a3e", "#1971c2", "#f08c00", "#e03131", "#6741d9"]

    for idx, key in enumerate(plot_keys):
        r = results[key]
        rounds_list = r.get("all_rounds", [])
        if not rounds_list:
            continue
        xs = [m["round"] for m in rounds_list]
        color = colors[idx % len(colors)]
        ls = "--" if key == "centralised" else "-"

        axes[0].plot(xs, [m["loss"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)
        axes[1].plot(xs, [m["accuracy"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)
        axes[2].plot(xs, [m["f1"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)

    axes[0].set_title("Global Test Loss vs. Rounds")
    axes[0].set_xlabel("Round / Epoch")
    axes[0].set_ylabel("BCE Loss")

    axes[1].set_title("Global Accuracy vs. Rounds")
    axes[1].set_xlabel("Round / Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)

    axes[2].set_title("Fraud F1-Score vs. Rounds")
    axes[2].set_xlabel("Round / Epoch")
    axes[2].set_ylabel("F1-Score")
    axes[2].set_ylim(0, 1.05)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), bbox_to_anchor=(0.5, 1.08), frameon=True)
    fig.suptitle("TrustFed Benchmark: Centralised vs. FedAvg vs. TrustFed (FL + Local DP)", y=1.14, fontsize=13, fontweight="bold")
    plt.tight_layout()

    p1 = out_dir / "accuracy_f1_rounds.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(str(p1))

    # 2. Privacy-Utility Trade-off Curve (DP regimes + FL no-DP reference)
    dp_entries = [
        results[k] for k in plot_keys
        if results[k].get("noise_multiplier", 0.0) > 0
    ]
    if dp_entries:
        dp_entries.sort(key=lambda x: x["cumulative_epsilon"])
        eps_vals = [e["cumulative_epsilon"] for e in dp_entries]
        acc_vals = [e["accuracy"] for e in dp_entries]
        f1_vals = [e["f1"] for e in dp_entries]
        auc_vals = [e["auc_roc"] for e in dp_entries]

        fig2, ax = plt.subplots(figsize=(8.5, 5.2))
        ax.plot(eps_vals, acc_vals, marker="o", linewidth=2, label="Accuracy", color="#1971c2")
        ax.plot(eps_vals, f1_vals, marker="s", linewidth=2, label="F1-Score", color="#e03131")
        ax.plot(eps_vals, auc_vals, marker="^", linewidth=2, label="ROC-AUC", color="#2b8a3e")

        for e in dp_entries:
            ax.annotate(
                f"σ={e['noise_multiplier']}\n(ε={e['cumulative_epsilon']:.2f})",
                (e["cumulative_epsilon"], e["f1"]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8.5,
            )

        if "fl_no_dp" in results:
            ax.axhline(results["fl_no_dp"]["f1"], linestyle="--", color="#e03131", alpha=0.45, label="FL No-DP F1")
            ax.axhline(results["fl_no_dp"]["auc_roc"], linestyle=":", color="#2b8a3e", alpha=0.45, label="FL No-DP AUC")

        ax.set_title(f"Privacy–Utility Trade-off (Fixed δ={DP_CONFIG.delta:.0e})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Cumulative Privacy Budget (ε) — Lower is Stronger Privacy")
        ax.set_ylabel("Evaluation Score")
        ax.set_ylim(0, 1.08)
        ax.legend(loc="lower right")
        plt.tight_layout()

        p2 = out_dir / "privacy_utility_tradeoff.png"
        fig2.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig2)
        saved_plots.append(str(p2))

    return saved_plots


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run_all_benchmarks(
    num_rounds: int = FL_CONFIG.num_rounds,
    local_epochs: int = FL_CONFIG.local_epochs,
    num_clients: int = FL_CONFIG.num_clients,
    seed: int = DATA_CONFIG.seed,
    out_dir: Path = ARTIFACTS_DIR,
    data_cfg: Optional[DataConfig] = None,
) -> dict:
    """Execute the full benchmark suite and write JSON, CSV, and PNG artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    partitioner = FederatedDataPartitioner(cfg=data_cfg, num_clients=num_clients)
    client_summary = partitioner.client_data_summary()

    results: dict = {
        "metadata": {
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "dirichlet_alpha": DATA_CONFIG.dirichlet_alpha,
            "delta": DP_CONFIG.delta,
            "max_grad_norm": DP_CONFIG.max_grad_norm,
            "dp_accounting": "Per-round analytic Gaussian bound + sequential composition across rounds",
            "non_iid_partitions": client_summary,
        }
    }

    # 1. Centralised upper bound
    results["centralised"] = run_centralised(
        partitioner, num_epochs=num_rounds, num_clients=num_clients, seed=seed
    )

    # 2. Standard FL without DP
    results["fl_no_dp"] = run_federated(
        partitioner, num_rounds=num_rounds, local_epochs=local_epochs,
        num_clients=num_clients, with_dp=False, seed=seed,
    )

    # 3. TrustFed (FL + Local DP) across 3 privacy regimes
    dp_regimes = [
        ("fl_dp_low_noise", 0.6, "TrustFed DP (Low Noise, σ=0.6)"),
        ("fl_dp_moderate", 1.1, "TrustFed DP (Moderate, σ=1.1)"),
        ("fl_dp_strong", 2.0, "TrustFed DP (Strong Privacy, σ=2.0)"),
    ]
    for key, sigma, lbl in dp_regimes:
        results[key] = run_federated(
            partitioner, num_rounds=num_rounds, local_epochs=local_epochs,
            num_clients=num_clients, with_dp=True, noise_multiplier=sigma,
            label=lbl, seed=seed,
        )

    # Save structured artifacts
    json_path = out_dir / "baseline_comparison.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    export_csv_reports(results, out_dir)
    plots = generate_plots(results, out_dir)

    logger.info("Benchmark JSON saved to %s", json_path)
    logger.info("Benchmark CSVs saved to %s", out_dir)
    for p in plots:
        logger.info("Plot generated: %s", p)

    # Print formatted comparison table
    print("\n" + "=" * 96)
    print(
        f"{'Method':<36} {'Loss':>7} {'Acc':>7} {'Prec':>7} "
        f"{'Rec':>7} {'F1':>7} {'AUC':>7} {'ε':>8} {'Time(s)':>8}"
    )
    print("=" * 96)
    for key, r in results.items():
        if key == "metadata":
            continue
        print(
            f"{r['label']:<36} {r['loss']:>7.4f} {r['accuracy']:>7.4f} "
            f"{r['precision']:>7.4f} {r['recall']:>7.4f} {r['f1']:>7.4f} "
            f"{r['auc_roc']:>7.4f} {r.get('cumulative_epsilon', 0.0):>8.4f} "
            f"{r['training_time_s']:>8.2f}"
        )
    print("=" * 96)
    print(f"Artifacts directory: {out_dir.resolve()}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustFed Baseline & Privacy-Utility Benchmark")
    parser.add_argument("--rounds", type=int, default=FL_CONFIG.num_rounds, help="Number of FL rounds / centralised epochs")
    parser.add_argument("--local-epochs", type=int, default=FL_CONFIG.local_epochs, help="Local epochs per round")
    parser.add_argument("--num-clients", type=int, default=FL_CONFIG.num_clients, help="Number of non-IID bank shards")
    parser.add_argument("--seed", type=int, default=DATA_CONFIG.seed, help="Random seed")
    parser.add_argument("--out-dir", type=str, default=str(ARTIFACTS_DIR), help="Output directory for JSON/CSV/PNG artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_all_benchmarks(
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        num_clients=args.num_clients,
        seed=args.seed,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
