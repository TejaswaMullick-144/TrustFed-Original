"""
TrustFed centralized configuration.

All tuneable parameters for the FL framework live here so that every module
can import from one place. Values may be overridden via environment variables
at runtime (useful for Docker / CI experiments).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Federated Learning Hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class FLConfig:
    """Global federated learning settings."""

    # Number of federated rounds
    num_rounds: int = int(os.environ.get("FL_NUM_ROUNDS", 10))

    # Local training epochs per round
    local_epochs: int = int(os.environ.get("FL_LOCAL_EPOCHS", 3))

    # Local batch size
    batch_size: int = int(os.environ.get("FL_BATCH_SIZE", 64))

    # Learning rate for local SGD
    learning_rate: float = float(os.environ.get("FL_LR", 1e-3))

    # Minimum fraction of clients that must respond to advance a round
    min_client_fraction: float = float(os.environ.get("FL_MIN_CLIENT_FRACTION", 0.5))

    # Seconds the server waits for client updates before timing out stragglers
    round_timeout_seconds: int = int(os.environ.get("FL_ROUND_TIMEOUT", 120))

    # Number of simulated bank nodes
    num_clients: int = int(os.environ.get("FL_NUM_CLIENTS", 3))


# ---------------------------------------------------------------------------
# Differential Privacy (DP) Settings
# ---------------------------------------------------------------------------

@dataclass
class DPConfig:
    """Differential privacy noise / budget configuration."""

    # Maximum L2-norm of gradient clipping (C)
    max_grad_norm: float = float(os.environ.get("DP_MAX_GRAD_NORM", 1.0))

    # Noise multiplier σ applied to the clipped gradient
    noise_multiplier: float = float(os.environ.get("DP_NOISE_MULTIPLIER", 1.1))

    # Target delta (probability of privacy failure) for (ε, δ)-DP
    delta: float = float(os.environ.get("DP_DELTA", 1e-5))

    # Hard cap on cumulative privacy budget; training stops when exceeded
    max_epsilon: float = float(os.environ.get("DP_MAX_EPSILON", 10.0))

    # Noise mechanism: "gaussian" or "laplace"
    mechanism: Literal["gaussian", "laplace"] = os.environ.get(
        "DP_MECHANISM", "gaussian"
    )  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Neural network architecture settings."""

    # Number of input features in the transaction dataset
    input_dim: int = int(os.environ.get("MODEL_INPUT_DIM", 30))

    # Hidden layer sizes
    hidden_dims: list[int] = field(
        default_factory=lambda: [128, 64, 32]
    )

    # Dropout probability
    dropout: float = float(os.environ.get("MODEL_DROPOUT", 0.3))

    # Number of output classes (binary fraud classification)
    num_classes: int = 2


# ---------------------------------------------------------------------------
# Data / Partitioning Settings
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    """Dataset and partitioning configuration."""

    # Random seed for reproducibility
    seed: int = int(os.environ.get("DATA_SEED", 42))

    # Total synthetic transactions to generate (if no real dataset)
    num_samples: int = int(os.environ.get("DATA_NUM_SAMPLES", 50_000))

    # Fraud class prevalence ratio (non-IID skew per client)
    fraud_ratio: float = float(os.environ.get("DATA_FRAUD_RATIO", 0.02))

    # Dirichlet concentration parameter for non-IID split (lower = more skewed)
    dirichlet_alpha: float = float(os.environ.get("DATA_DIRICHLET_ALPHA", 0.5))

    # Path to persisted parquet dataset (auto-generated if absent)
    dataset_path: str = os.environ.get("DATA_DATASET_PATH", "data/transactions.parquet")

    # Test-set fraction (held out centrally for evaluation)
    test_fraction: float = float(os.environ.get("DATA_TEST_FRACTION", 0.2))


# ---------------------------------------------------------------------------
# Server / Orchestrator Settings
# ---------------------------------------------------------------------------

@dataclass
class ServerConfig:
    """FastAPI orchestrator settings."""

    host: str = os.environ.get("SERVER_HOST", "127.0.0.1")
    port: int = int(os.environ.get("SERVER_PORT", 8000))

    # SQLite database URL (use postgresql+asyncpg://... for Postgres)
    database_url: str = os.environ.get(
        "DATABASE_URL", "sqlite:///./trustfed.db"
    )

    # Directory for model checkpoint (.pt) files
    checkpoint_dir: str = os.environ.get("CHECKPOINT_DIR", "checkpoints")

    # API shared secret for client authentication
    api_secret: str = os.environ.get("FL_API_SECRET", "trustfed-secret-2024")

    # Whether to reload FastAPI on code changes (dev mode)
    reload: bool = bool(int(os.environ.get("SERVER_RELOAD", 0)))


# ---------------------------------------------------------------------------
# Convenience singleton instances (import these throughout the project)
# ---------------------------------------------------------------------------

FL_CONFIG = FLConfig()
DP_CONFIG = DPConfig()
MODEL_CONFIG = ModelConfig()
DATA_CONFIG = DataConfig()
SERVER_CONFIG = ServerConfig()
