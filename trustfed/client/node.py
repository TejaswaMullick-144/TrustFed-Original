"""
Client Node Engine — independent bank node worker.

Each invocation of this module represents one isolated financial institution
that:
  1. Registers with the TrustFed orchestrator.
  2. Fetches the current global model.
  3. Trains on its private (non-IID) local shard.
  4. Applies Local Differential Privacy (gradient clipping + calibrated noise).
  5. Uploads only the privacy-protected parameter update.
  6. Repeats for each federated round until training completes.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import Optional

import requests
import torch
import torch.nn as nn
from torch.optim import Adam

from trustfed.config import FL_CONFIG, DP_CONFIG, DATA_CONFIG, SERVER_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner, TransactionDataset
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import DPEngine

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _headers() -> dict[str, str]:
    return {"X-API-Key": SERVER_CONFIG.api_secret}


def _server_url(path: str) -> str:
    return f"http://{SERVER_CONFIG.host}:{SERVER_CONFIG.port}{path}"


# ---------------------------------------------------------------------------
# Client Node
# ---------------------------------------------------------------------------

class ClientNode:
    """
    TrustFed bank node — trains locally and uploads DP-protected updates.

    Parameters
    ----------
    client_id  : Unique identifier (e.g., "bank_A").
    client_idx : Integer index used to slice the federated data partition.
    name       : Human-readable institution name.
    """

    def __init__(
        self,
        client_id: str,
        client_idx: int,
        name: Optional[str] = None,
    ) -> None:
        self.client_id = client_id
        self.client_idx = client_idx
        self.name = name or client_id

        # Local model (cloned per round from global weights)
        self.model: FraudNet = build_model()

        # DP engine with per-client budget tracker
        self.dp_engine = DPEngine()

        # Data partitioner (each client loads its own shard)
        partitioner = FederatedDataPartitioner()
        self.train_ds, self.val_ds = partitioner.get_client_datasets(client_idx)
        self.train_loader = partitioner.get_dataloader(
            self.train_ds,
            batch_size=FL_CONFIG.batch_size,
            use_weighted_sampler=False,
            shuffle=True,
        )

        logger.info(
            "[%s] Loaded %d train / %d val samples (fraud ratio: %.2f%%)",
            self.client_id,
            len(self.train_ds),
            len(self.val_ds),
            self.train_ds.class_counts().get(1, 0) / max(len(self.train_ds), 1) * 100,
        )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Register this node with the orchestrator (retries on failure)."""
        for attempt in range(5):
            try:
                resp = requests.post(
                    _server_url("/client/register"),
                    json={"client_id": self.client_id, "name": self.name},
                    headers=_headers(),
                    timeout=10,
                )
                resp.raise_for_status()
                logger.info("[%s] Registered with orchestrator.", self.client_id)
                return
            except Exception as exc:
                logger.warning(
                    "[%s] Registration attempt %d failed: %s", self.client_id, attempt + 1, exc
                )
                time.sleep(3)
        raise RuntimeError(f"[{self.client_id}] Could not register after 5 attempts.")

    # ------------------------------------------------------------------
    # Fetch global weights
    # ------------------------------------------------------------------

    def fetch_global_weights(self) -> dict:
        """Download the current global model weights from the orchestrator."""
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = requests.get(
                    _server_url("/model/weights"),
                    headers=_headers(),
                    timeout=30,
                )
                resp.raise_for_status()
                payload = resp.json()
                raw = base64.b64decode(payload["state_dict_b64"])
                buf = io.BytesIO(raw)
                state_dict = torch.load(buf, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state_dict)
                logger.info(
                    "[%s] Fetched global weights for round %d.",
                    self.client_id, payload.get("round", "?")
                )
                return payload
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "[%s] Fetch global weights attempt %d failed: %s",
                    self.client_id, attempt + 1, exc,
                )
                time.sleep(2)
        raise RuntimeError(f"[{self.client_id}] Failed to fetch weights: {last_exc}")

    # ------------------------------------------------------------------
    # Local training
    # ------------------------------------------------------------------

    def _local_train(self) -> tuple[float, float, int]:
        """
        Train the local model for ``local_epochs`` epochs.

        Returns (avg_loss, accuracy, total_steps)
        """
        self.model.train()
        pos_weight = self.train_ds.pos_weight()
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = Adam(self.model.parameters(), lr=FL_CONFIG.learning_rate)

        total_loss = 0.0
        correct = 0
        total = 0
        num_steps = 0

        for epoch in range(FL_CONFIG.local_epochs):
            for X_batch, y_batch in self.train_loader:
                if X_batch.size(0) < 2:
                    continue
                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()

                # ----- DP: clip gradients -----
                pre_clip_norm = self.dp_engine.clip_gradients(self.model)

                # ----- DP: inject noise calibrated to batch sensitivity C/B -----
                self.dp_engine.add_noise(self.model, batch_size=len(X_batch))

                optimizer.step()

                total_loss += loss.item()
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)
                num_steps += 1

        avg_loss = total_loss / max(num_steps, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy, num_steps

    # ------------------------------------------------------------------
    # Upload update
    # ------------------------------------------------------------------

    def _upload_update(
        self,
        round_number: int,
        local_loss: float,
        local_accuracy: float,
        eps_spent: float,
    ) -> bool:
        """
        Serialise local model and POST it to the orchestrator.
        Returns True if accepted, False if stale / rejected.
        """
        weights_bytes = self.model.get_state_bytes()
        state_dict_b64 = base64.b64encode(weights_bytes).decode("utf-8")

        payload = {
            "client_id": self.client_id,
            "round_number": round_number,
            "state_dict_b64": state_dict_b64,
            "n_samples": len(self.train_ds),
            "local_loss": round(local_loss, 6),
            "local_accuracy": round(local_accuracy, 6),
            "epsilon_spent": round(eps_spent, 6),
        }
        try:
            resp = requests.post(
                _server_url("/model/update"),
                json=payload,
                headers=_headers(),
                timeout=60,
            )
            resp.raise_for_status()
            result = resp.json()
            logger.info(
                "[%s] Update uploaded for round %d — %d/%d clients responded.",
                self.client_id,
                round_number,
                result.get("responded", "?"),
                result.get("registered", "?"),
            )
            return True
        except requests.HTTPError as err:
            err_resp = err.response
            if err_resp is not None and err_resp.status_code == 400 and "Stale update" in err_resp.text:
                logger.warning(
                    "[%s] Update for round %d was rejected by server as stale.",
                    self.client_id, round_number,
                )
                return False
            raise

    # ------------------------------------------------------------------
    # Round participation
    # ------------------------------------------------------------------

    def participate_in_round(self, round_number: int) -> bool:
        """
        Execute one full federated round:
        fetch → train → DP → upload.
        """
        logger.info("[%s] === Round %d start ===", self.client_id, round_number)

        # 1. Fetch global weights
        self.fetch_global_weights()

        # 2. Local training with DP
        local_loss, local_acc, num_steps = self._local_train()

        # 3. Compute and record DP budget spent in this round
        eps_round = self.dp_engine.compute_round_epsilon(
            dataset_size=len(self.train_ds),
            batch_size=FL_CONFIG.batch_size,
            num_steps=num_steps,
        )
        self.dp_engine.record_round(eps_round)
        cumulative_eps = self.dp_engine.budget.cumulative_epsilon

        logger.info(
            "[%s] Round %d trained | loss=%.4f acc=%.4f ε_round=%.4f ε_total=%.4f",
            self.client_id, round_number, local_loss, local_acc, eps_round, cumulative_eps,
        )

        # Check privacy budget
        if self.dp_engine.is_budget_exhausted():
            logger.warning(
                "[%s] Privacy budget exhausted (ε=%.2f). Stopping participation.",
                self.client_id, cumulative_eps,
            )
            return False

        # 4. Upload DP-protected parameters
        return self._upload_update(round_number, local_loss, local_acc, eps_round)

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def run(
        self,
        num_rounds: Optional[int] = None,
        drop_after_round: Optional[int] = None,
    ) -> None:
        """
        Register and participate in all federated rounds.
        Polls session status to know when rounds advance.
        """
        self.register()
        num_rounds = num_rounds or FL_CONFIG.num_rounds
        last_round_participated = 0

        logger.info("[%s] Starting FL participation (%d rounds).", self.client_id, num_rounds)

        registered_session_id: Optional[int] = None
        target_round = 1
        while target_round <= num_rounds:
            # ----------------------------------------------------------------
            # Wait until the server has advanced to current_round == target_round - 1
            # i.e. it's ready to receive updates for target_round
            # ----------------------------------------------------------------
            while True:
                try:
                    resp = requests.get(
                        _server_url("/session/status"),
                        headers=_headers(),
                        timeout=10,
                    )
                    resp.raise_for_status()
                    status = resp.json()
                    srv_round = status.get("current_round", 0)
                    srv_status = status.get("status", "unknown")
                    srv_session_id = status.get("session_id")
                    srv_reg_count = status.get("num_registered_clients", 0)

                    # Re-register automatically if server restarted or a new session started
                    if srv_reg_count == 0 or (
                        srv_session_id is not None and srv_session_id != registered_session_id
                    ):
                        if (
                            registered_session_id is not None
                            and srv_session_id is not None
                            and srv_session_id != registered_session_id
                        ):
                            logger.info(
                                "[%s] New session %s detected — resetting round state.",
                                self.client_id, srv_session_id,
                            )
                            target_round = 1
                            last_round_participated = 0
                            self.dp_engine = DPEngine()
                        self.register()
                        if srv_session_id is not None:
                            registered_session_id = srv_session_id

                    if srv_status == "completed":
                        if last_round_participated > 0:
                            logger.info("[%s] Session completed by server.", self.client_id)
                            return
                        logger.info("[%s] Previous session completed; waiting for new session…", self.client_id)
                        time.sleep(3)
                        continue

                    if srv_status in ("no_active_session", "unknown"):
                        logger.info("[%s] Waiting for session to start…", self.client_id)
                        time.sleep(3)
                        continue

                    # Server hasn't reached the round before our target yet — wait
                    if srv_round < target_round - 1:
                        time.sleep(1.5)
                        continue

                    # Server has already moved PAST our target (we were slow).
                    # Skip ahead so we don't send a stale update.
                    if srv_round >= target_round:
                        skipped = srv_round - target_round + 1
                        logger.warning(
                            "[%s] Server already at round %d; skipping %d round(s).",
                            self.client_id, srv_round, skipped,
                        )
                        target_round = srv_round + 1
                        if target_round > num_rounds:
                            logger.info("[%s] No more rounds to participate in.", self.client_id)
                            return
                        continue

                    # srv_round == target_round - 1 → we're right on time
                    break

                except Exception as exc:
                    logger.warning("[%s] Status poll error: %s", self.client_id, exc)
                    time.sleep(3)

            if target_round > num_rounds:
                break

            # Check privacy budget
            if self.dp_engine.is_budget_exhausted():
                logger.warning("[%s] Budget exhausted — exiting.", self.client_id)
                break

            success = self.participate_in_round(target_round)
            if success:
                last_round_participated = target_round

            if drop_after_round is not None and last_round_participated >= drop_after_round:
                logger.warning(
                    "[%s] Simulating node dropout after round %d (--drop-after-round=%d).",
                    self.client_id, last_round_participated, drop_after_round,
                )
                return

            target_round += 1

            # Small pause before polling for next round
            time.sleep(0.5)

        logger.info(
            "[%s] Training complete. Participated in %d rounds. Final ε=%.4f",
            self.client_id,
            last_round_participated,
            self.dp_engine.budget.cumulative_epsilon,
        )
        logger.info("[%s] Privacy budget summary: %s", self.client_id,
                    self.dp_engine.budget_summary())
