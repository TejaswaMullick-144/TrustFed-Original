"""
FedAvg aggregator with weighted averaging, robust straggler handling,
and optional model checkpointing.
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Optional

import torch

from trustfed.config import FL_CONFIG, SERVER_CONFIG, FLConfig, ServerConfig
from trustfed.models.fraud_net import FraudNet, build_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------

class FedAvgAggregator:
    """
    Federated Averaging (McMahan et al., 2017) with weighted aggregation.

    Each participating client contributes weights proportional to its local
    dataset size (``n_samples``).  Stragglers (clients that miss the deadline)
    are excluded automatically — the round proceeds as long as at least
    ``min_client_fraction`` of registered clients have responded.

    Parameters
    ----------
    fl_cfg   : FLConfig — round / fraction settings.
    srv_cfg  : ServerConfig — checkpoint directory.
    """

    def __init__(
        self,
        fl_cfg: Optional[FLConfig] = None,
        srv_cfg: Optional[ServerConfig] = None,
    ) -> None:
        self.fl_cfg = fl_cfg or FL_CONFIG
        self.srv_cfg = srv_cfg or SERVER_CONFIG
        self._global_model: FraudNet = build_model()
        self._round: int = 0

        # Ensure checkpoint directory exists
        Path(self.srv_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def global_model(self) -> FraudNet:
        """Current global model."""
        return self._global_model

    @property
    def current_round(self) -> int:
        return self._round

    # ------------------------------------------------------------------
    # Core FedAvg
    # ------------------------------------------------------------------

    def aggregate(
        self,
        client_updates: list[dict],
    ) -> dict[str, torch.Tensor]:
        """
        Perform weighted FedAvg aggregation.

        Parameters
        ----------
        client_updates : list of dicts, each with:
            - ``state_dict``  : dict[str, Tensor] — local model state dict.
            - ``n_samples``   : int — number of training samples used.
            - ``client_id``   : str — identifier for logging.

        Returns
        -------
        New global state dict (also applied to ``self._global_model`` in-place).
        """
        if not client_updates:
            logger.warning("No client updates to aggregate in round %d", self._round + 1)
            return self._global_model.state_dict()

        total_samples = sum(u["n_samples"] for u in client_updates)
        if total_samples == 0:
            logger.warning("Total sample count is 0; skipping aggregation.")
            return self._global_model.state_dict()

        # Initialise accumulator with zeros (matching global model keys)
        global_sd = self._global_model.state_dict()
        new_sd: dict[str, torch.Tensor] = {}
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = torch.zeros_like(val, dtype=torch.float32)
            else:
                new_sd[key] = torch.zeros_like(val)

        # Weighted sum (float tensors averaged by n_k / N_t; int buffers take max)
        weight_summary: list[str] = []
        for update in client_updates:
            weight = update["n_samples"] / total_samples
            weight_summary.append(f"{update['client_id']}:{weight:.3f}")
            client_sd = update["state_dict"]
            for key, acc in new_sd.items():
                param = client_sd[key].to(acc.device)
                if acc.is_floating_point():
                    acc.add_(param.float() * weight)
                else:
                    # Non-floating buffers such as BatchNorm num_batches_tracked
                    new_sd[key] = torch.maximum(acc, param.to(acc.dtype))

        # Cast floating tensors back to original dtypes
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = new_sd[key].to(val.dtype)

        # Apply to global model
        self._global_model.load_state_dict(new_sd)
        self._round += 1

        logger.info(
            "Round %d aggregated: %d clients (%s), %d total samples",
            self._round,
            len(client_updates),
            ", ".join(weight_summary),
            total_samples,
        )
        return new_sd

    # ------------------------------------------------------------------
    # Straggler / participation check
    # ------------------------------------------------------------------

    def has_quorum(self, responded: int, registered: int) -> bool:
        """
        Return True if enough clients responded to proceed with aggregation.
        """
        if registered == 0:
            return False
        return (responded / registered) >= self.fl_cfg.min_client_fraction

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def get_global_weights_bytes(self) -> bytes:
        """Serialise global model state dict as bytes for broadcast."""
        return self._global_model.get_state_bytes()

    def load_weights_from_bytes(self, data: bytes) -> None:
        """Load global model state dict from raw bytes."""
        import io
        buf = io.BytesIO(data)
        sd = torch.load(buf, map_location="cpu", weights_only=True)
        self._global_model.load_state_dict(sd)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, metadata: Optional[dict] = None) -> str:
        """
        Save global model checkpoint to disk.

        Returns the checkpoint file path.
        """
        ckpt_dir = Path(self.srv_cfg.checkpoint_dir)
        ckpt_path = ckpt_dir / f"round_{self._round:04d}.pt"
        payload = {
            "round": self._round,
            "state_dict": self._global_model.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, ckpt_path)
        logger.info("Checkpoint saved: %s", ckpt_path)
        return str(ckpt_path)

    def load_checkpoint(self, path: str) -> dict:
        """Load a checkpoint and restore the global model."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self._global_model.load_state_dict(payload["state_dict"])
        self._round = payload["round"]
        logger.info("Checkpoint loaded from %s (round %d)", path, self._round)
        return payload.get("metadata", {})

    def latest_checkpoint_path(self) -> Optional[str]:
        """Return path to the most recent checkpoint, or None."""
        ckpt_dir = Path(self.srv_cfg.checkpoint_dir)
        checkpoints = sorted(ckpt_dir.glob("round_*.pt"))
        return str(checkpoints[-1]) if checkpoints else None
