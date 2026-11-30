"""
FraudNet — PyTorch tabular classification model for fraud detection.

Architecture: MLP with BatchNorm, Dropout, and a final sigmoid head
(binary cross-entropy compatible) or softmax head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from trustfed.config import MODEL_CONFIG, ModelConfig


class FraudNet(nn.Module):
    """
    Multi-layer perceptron for tabular fraud classification.

    Parameters
    ----------
    cfg : ModelConfig, optional
        Architecture configuration. Defaults to global MODEL_CONFIG.
    """

    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        cfg = cfg or MODEL_CONFIG

        layers: list[nn.Module] = []
        in_dim = cfg.input_dim
        for hidden_dim in cfg.hidden_dims:
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=cfg.dropout),
            ]
            in_dim = hidden_dim

        # Final classification head — single logit for binary BCEWithLogitsLoss
        layers.append(nn.Linear(in_dim, 1))

        self.network = nn.Sequential(*layers)
        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Kaiming initialisation for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (batch, input_dim)

        Returns
        -------
        Tensor of shape (batch,) — raw logits (not probabilities).
        """
        return self.network(x).squeeze(-1)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def get_state_bytes(self) -> bytes:
        """Serialise model state dict to raw bytes for network transfer."""
        import io
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        return buf.getvalue()

    @classmethod
    def from_state_bytes(cls, data: bytes, cfg: Optional[ModelConfig] = None) -> "FraudNet":
        """Deserialise a FraudNet from raw bytes."""
        import io
        model = cls(cfg)
        buf = io.BytesIO(data)
        state_dict = torch.load(buf, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_model(cfg: Optional[ModelConfig] = None) -> FraudNet:
    """Create a FraudNet with optional config override."""
    return FraudNet(cfg)
