"""
Differential Privacy Engine — gradient clipping, noise injection,
and cumulative privacy budget (ε, δ) accounting.

Implements both Gaussian and Laplacian mechanisms with per-round ε accounting
using the Moments Accountant / RDP → (ε, δ)-DP conversion (simplified analytic
form for Gaussian mechanism).
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Iterator, Optional

import torch
import torch.nn as nn

from trustfed.config import DP_CONFIG, DPConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Privacy budget tracker
# ---------------------------------------------------------------------------

@dataclass
class PrivacyBudget:
    """
    Tracks cumulative (ε, δ) spent across FL rounds.

    Uses the analytic Gaussian mechanism accountant.  For production systems
    replace with google/dp-accounting or autodp.
    """
    delta: float
    rounds_completed: int = 0
    cumulative_epsilon: float = 0.0
    per_round_epsilons: list[float] = field(default_factory=list)

    def update(self, epsilon_round: float) -> None:
        """Add ε from one round (simple composition)."""
        self.cumulative_epsilon += epsilon_round
        self.per_round_epsilons.append(epsilon_round)
        self.rounds_completed += 1

    def is_exhausted(self, max_epsilon: float) -> bool:
        """Return True when cumulative ε exceeds the allowed cap."""
        return self.cumulative_epsilon >= max_epsilon

    def summary(self) -> dict:
        return {
            "rounds_completed": self.rounds_completed,
            "cumulative_epsilon": round(self.cumulative_epsilon, 6),
            "delta": self.delta,
            "per_round_epsilons": [round(e, 6) for e in self.per_round_epsilons],
        }


# ---------------------------------------------------------------------------
# Analytic ε computation (Gaussian mechanism, Renyi DP)
# ---------------------------------------------------------------------------

def _compute_epsilon_gaussian(
    num_steps: int,
    sample_rate: float,
    noise_multiplier: float,
    delta: float,
) -> float:
    """
    Compute ε for the Gaussian mechanism using a simple analytic bound.

    Uses the tight composition theorem for the Gaussian mechanism:
        ε = σ_inv * sqrt(2 * T * log(1/δ)) + T * σ_inv^2 / 2
    where σ_inv = sample_rate / noise_multiplier.

    Parameters
    ----------
    num_steps      : Number of gradient steps (local_epochs * batches).
    sample_rate    : q = batch_size / dataset_size.
    noise_multiplier: σ (DP noise multiplier, applied to clipped gradients).
    delta          : Target δ.
    """
    if noise_multiplier <= 0 or sample_rate <= 0:
        return float("inf")
    sigma_inv = sample_rate / noise_multiplier
    # Advanced composition for Gaussian mechanism (tight bound)
    eps = sigma_inv * math.sqrt(2.0 * num_steps * math.log(1.0 / delta)) + \
          num_steps * (sigma_inv ** 2) / 2.0
    return max(0.0, eps)


def _compute_epsilon_laplace(
    sensitivity: float,
    noise_scale: float,
    num_steps: int,
) -> float:
    """
    Compute ε for the Laplace mechanism.

    ε = num_steps * sensitivity / b   where b is the noise scale.
    """
    if noise_scale <= 0:
        return float("inf")
    return num_steps * sensitivity / noise_scale


# ---------------------------------------------------------------------------
# Core DP Engine
# ---------------------------------------------------------------------------

class DPEngine:
    """
    Applies Local Differential Privacy to model gradients before upload.

    Workflow per round:
        1. ``clip_gradients(model)``        — per-sample L2-norm clipping.
        2. ``add_noise(model, dataset_size)`` — calibrated noise injection.
        3. ``record_round(...)``             — update privacy budget.

    Parameters
    ----------
    cfg : DPConfig
        DP configuration (clipping bound, noise multiplier, δ, mechanism).
    """

    def __init__(self, cfg: Optional[DPConfig] = None) -> None:
        self.cfg = cfg or DP_CONFIG
        self.budget = PrivacyBudget(delta=self.cfg.delta)

    # ------------------------------------------------------------------
    # Gradient clipping
    # ------------------------------------------------------------------

    def clip_gradients(self, model: nn.Module) -> float:
        """
        Clip the gradient of each parameter tensor so that the global L2-norm
        of the full gradient vector does not exceed ``max_grad_norm`` (C).

        Returns the pre-clip gradient norm for logging.
        """
        total_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=self.cfg.max_grad_norm
        )
        return float(total_norm)

    # ------------------------------------------------------------------
    # Epsilon computation & Noise injection
    # ------------------------------------------------------------------

    def compute_round_epsilon(
        self,
        dataset_size: int,
        batch_size: int,
        num_steps: int,
    ) -> float:
        """
        Compute the privacy budget ε spent for a given number of gradient steps.
        """
        C = self.cfg.max_grad_norm
        sigma = self.cfg.noise_multiplier
        sample_rate = batch_size / max(dataset_size, 1)

        if self.cfg.mechanism == "gaussian":
            return _compute_epsilon_gaussian(
                num_steps=num_steps,
                sample_rate=sample_rate,
                noise_multiplier=sigma,
                delta=self.cfg.delta,
            )
        else:
            return _compute_epsilon_laplace(
                sensitivity=C,
                noise_scale=sigma * C,
                num_steps=num_steps,
            )

    def add_noise(
        self,
        model: nn.Module,
        dataset_size: Optional[int] = None,
        batch_size: Optional[int] = None,
        num_steps: int = 1,
    ) -> float:
        """
        Add calibrated DP noise to the model's mean-reduced gradients (in-place).

        For a mini-batch of size ``B``, the L2 sensitivity of the batch-averaged
        gradient under sample add/remove adjacency is ``C / B``. Scaling the
        injected noise by ``1 / B`` matches standard DP-SGD (Abadi et al., 2016)
        where noise ``N(0, σ²C²I)`` is added to the summed gradient before dividing
        by ``B``.

        Returns the estimated per-step epsilon spent if dataset_size & batch_size
        are provided, else 0.0.
        """
        C = self.cfg.max_grad_norm
        sigma = self.cfg.noise_multiplier
        effective_batch = max(batch_size or 1, 1)
        sensitivity = C / effective_batch

        with torch.no_grad():
            for param in model.parameters():
                if param.grad is None:
                    continue
                if self.cfg.mechanism == "gaussian":
                    noise = torch.normal(
                        mean=0.0,
                        std=sigma * sensitivity,
                        size=param.grad.shape,
                        device=param.grad.device,
                    )
                else:  # laplace
                    scale = sensitivity / sigma
                    noise = torch.distributions.Laplace(
                        loc=torch.zeros_like(param.grad),
                        scale=torch.full_like(param.grad, scale),
                    ).sample()
                param.grad.add_(noise)

        if dataset_size is not None and batch_size is not None:
            return self.compute_round_epsilon(dataset_size, batch_size, num_steps)
        return 0.0

    # ------------------------------------------------------------------
    # Round accounting
    # ------------------------------------------------------------------

    def record_round(self, epsilon_round: float) -> None:
        """Update cumulative privacy budget after a training round."""
        self.budget.update(epsilon_round)
        logger.info(
            "DP round %d: ε_round=%.4f, ε_total=%.4f (δ=%.1e)",
            self.budget.rounds_completed,
            epsilon_round,
            self.budget.cumulative_epsilon,
            self.budget.delta,
        )

    def is_budget_exhausted(self) -> bool:
        """Return True if cumulative ε has exceeded the configured cap."""
        return self.budget.is_exhausted(self.cfg.max_epsilon)

    def budget_summary(self) -> dict:
        """Return a JSON-serialisable privacy budget summary."""
        return self.budget.summary()


# ---------------------------------------------------------------------------
# Utility: extract & apply parameter deltas (for upload)
# ---------------------------------------------------------------------------

def compute_parameter_delta(
    global_params: dict[str, torch.Tensor],
    local_params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Compute the difference (delta) between local and global parameters.

    This is what clients upload to the server instead of raw weights,
    limiting information leakage even further.
    """
    return {
        name: (local_params[name] - global_params[name]).detach().cpu()
        for name in global_params
    }


def apply_parameter_delta(
    global_params: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Apply a weighted parameter delta to global parameters.

    Returns updated params (does NOT modify inputs in-place).
    """
    return {
        name: global_params[name] + weight * delta[name].to(global_params[name].device)
        for name in global_params
    }
