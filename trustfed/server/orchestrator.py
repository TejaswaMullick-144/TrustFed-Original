"""
FastAPI orchestrator — the central TrustFed server.

Responsibilities
----------------
- Client registration & authentication (shared API secret in header).
- Global model broadcast (GET /model/weights).
- Client update reception (POST /model/update).
- Round synchronisation & FedAvg aggregation on deadline.
- Global evaluation after each round.
- Metrics persistence in SQLite via SQLAlchemy.
- REST endpoints for dashboard / monitoring.
"""
from __future__ import annotations

import base64
import datetime
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import torch
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy.orm import Session

from trustfed.config import FL_CONFIG, DP_CONFIG, SERVER_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.models.fraud_net import FraudNet
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import (
    ClientNode,
    ClientUpdate,
    Checkpoint,
    FLSession,
    RoundLog,
    get_db,
    init_db,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Application-level state (shared across request handlers)
# ---------------------------------------------------------------------------

class AppState:
    """Mutable server-side state shared across rounds."""

    def __init__(self) -> None:
        self.aggregator = FedAvgAggregator()
        self.partitioner = FederatedDataPartitioner()
        self.global_test_ds = self.partitioner.get_global_test_dataset()

        self.session_id: Optional[int] = None
        self.session_name: str = "default"
        self.current_round: int = 0
        self.total_rounds: int = FL_CONFIG.num_rounds
        self.round_start_time: Optional[float] = None
        self.latest_checkpoint: Optional[str] = None

        # Pending updates for the current round: {client_id: update_dict}
        self._updates: dict[str, dict] = {}
        self._registered_clients: set[str] = set()
        self._dropped_clients: set[str] = set()
        self._lock = threading.Lock()
        self._agg_lock = threading.Lock()

        # Cumulative epsilon (across all clients, averaged)
        self.cumulative_epsilon: float = 0.0

        # How many clients the session was started with (set at session start)
        self.expected_clients: int = 0

    def register_client(self, client_id: str) -> None:
        with self._lock:
            self._registered_clients.add(client_id)
            self._dropped_clients.discard(client_id)

    def add_update(self, client_id: str, update: dict) -> None:
        with self._lock:
            self._updates[client_id] = update

    def get_updates(self) -> list[dict]:
        with self._lock:
            return list(self._updates.values())

    def clear_updates(self) -> None:
        with self._lock:
            self._updates.clear()

    def num_registered(self) -> int:
        with self._lock:
            return len(self._registered_clients)

    def num_dropped(self) -> int:
        with self._lock:
            return len(self._dropped_clients)

    def active_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._registered_clients)

    def dropped_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._dropped_clients)

    def mark_stragglers_dropped(self, responded_ids: set[str]) -> list[str]:
        """Move active clients that missed the round deadline to dropped set."""
        with self._lock:
            missing = sorted(self._registered_clients - responded_ids)
            for cid in missing:
                self._registered_clients.discard(cid)
                self._dropped_clients.add(cid)
            return missing

    def num_responded(self) -> int:
        with self._lock:
            return len(self._updates)

    def has_quorum(self) -> bool:
        with self._lock:
            total_known = len(self._registered_clients) + len(self._dropped_clients)
            responded = len(self._updates)
        return self.aggregator.has_quorum(responded, total_known)

    def all_clients_responded(self) -> bool:
        """
        True when at least min(2, FL_CONFIG.num_clients) clients are registered
        and every active registered client has submitted an update this round.
        """
        with self._lock:
            min_required = min(2, FL_CONFIG.num_clients)
            if len(self._registered_clients) < min_required:
                return False
            return len(self._updates) >= len(self._registered_clients)

    def is_training_active(self) -> bool:
        return (
            self.session_id is not None
            and self.current_round < self.total_rounds
        )


APP_STATE = AppState()


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB and global state on startup."""
    init_db()
    logger.info("TrustFed orchestrator started — DB initialised.")
    yield
    logger.info("TrustFed orchestrator shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TrustFed Orchestrator",
    description="Privacy-preserving Federated Learning for financial fraud detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def verify_auth(x_api_key: str = Header(...)) -> None:
    """Validate the shared API secret."""
    if x_api_key != SERVER_CONFIG.api_secret:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    client_id: str
    name: Optional[str] = None


class UpdateRequest(BaseModel):
    client_id: str
    round_number: int
    state_dict_b64: str          # base64-encoded torch state dict bytes
    n_samples: int
    local_loss: Optional[float] = None
    local_accuracy: Optional[float] = None
    epsilon_spent: Optional[float] = 0.0


class SessionStartRequest(BaseModel):
    name: str = "default"
    num_rounds: Optional[int] = None


# ---------------------------------------------------------------------------
# Helper: global evaluation
# ---------------------------------------------------------------------------

def _evaluate_global_model(model: FraudNet) -> dict[str, float]:
    """Evaluate the global model on the held-out test set."""
    model.eval()
    test_ds = APP_STATE.global_test_ds
    all_logits: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        # Process in mini-batches
        batch_size = 512
        for start in range(0, len(test_ds), batch_size):
            X_batch = test_ds.X[start : start + batch_size]
            y_batch = test_ds.y[start : start + batch_size]
            logits = model(X_batch)
            all_logits.extend(logits.tolist())
            all_labels.extend(y_batch.int().tolist())

    logits_t = torch.tensor(all_logits)
    labels_t = torch.tensor(all_labels)

    # BCE loss
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_t, labels_t.float()
    ).item()

    probs = torch.sigmoid(logits_t).numpy()
    preds = (probs >= 0.5).astype(int)
    labels_np = np.array(all_labels)

    metrics = {
        "loss": round(loss, 6),
        "accuracy": round(accuracy_score(labels_np, preds), 6),
        "f1": round(f1_score(labels_np, preds, zero_division=0), 6),
        "precision": round(precision_score(labels_np, preds, zero_division=0), 6),
        "recall": round(recall_score(labels_np, preds, zero_division=0), 6),
    }
    try:
        metrics["auc_roc"] = round(roc_auc_score(labels_np, probs), 6)
    except Exception:
        metrics["auc_roc"] = 0.0
    return metrics


# ---------------------------------------------------------------------------
# Background task: attempt aggregation
# ---------------------------------------------------------------------------

def _try_aggregate(db: Session, round_start: float, timed_out: bool = False) -> None:
    """
    Attempt FedAvg aggregation.  Called after each client update and
    also by the straggler-timeout background task.
    """
    with APP_STATE._agg_lock:
        if not APP_STATE.is_training_active():
            return

        updates = APP_STATE.get_updates()
        if not updates or not APP_STATE.has_quorum():
            return  # wait for more clients

        target_round = APP_STATE.current_round + 1
        if timed_out:
            responded_ids = {u["client_id"] for u in updates}
            dropped = APP_STATE.mark_stragglers_dropped(responded_ids)
            if dropped:
                logger.warning(
                    "Client(s) %s missed round %d deadline — marked dropped; continuing with %d active client(s).",
                    dropped, target_round, APP_STATE.num_registered(),
                )
                for cid in dropped:
                    node = db.query(ClientNode).filter_by(client_id=cid).first()
                    if node:
                        node.is_active = False

        # Build state-dict list from base64 payloads
        client_updates_for_agg: list[dict] = []
        for u in updates:
            raw = base64.b64decode(u["state_dict_b64"])
            buf = io.BytesIO(raw)
            sd = torch.load(buf, map_location="cpu", weights_only=True)
            client_updates_for_agg.append(
                {
                    "state_dict": sd,
                    "n_samples": u["n_samples"],
                    "client_id": u["client_id"],
                }
            )

        # Aggregate
        round_wall_start = APP_STATE.round_start_time or round_start
        APP_STATE.aggregator.aggregate(client_updates_for_agg)
        duration = time.time() - round_wall_start

        # Evaluate
        metrics = _evaluate_global_model(APP_STATE.aggregator.global_model)

        # Update epsilon
        epsilons = [u.get("epsilon_spent", 0.0) or 0.0 for u in updates]
        round_epsilon = float(np.mean(epsilons)) if epsilons else 0.0
        APP_STATE.cumulative_epsilon += round_epsilon

        # Checkpoint
        ckpt_path = APP_STATE.aggregator.save_checkpoint(metadata=metrics)
        APP_STATE.latest_checkpoint = ckpt_path

        # Persist to DB
        round_log = RoundLog(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            global_loss=metrics["loss"],
            global_accuracy=metrics["accuracy"],
            global_f1=metrics["f1"],
            global_precision=metrics["precision"],
            global_recall=metrics["recall"],
            auc_roc=metrics.get("auc_roc"),
            num_clients_participated=len(updates),
            cumulative_epsilon=APP_STATE.cumulative_epsilon,
            duration_seconds=round(duration, 3),
            checkpoint_path=ckpt_path,
        )
        db.add(round_log)
        db.flush()

        for u in updates:
            db.add(ClientUpdate(
                round_log_id=round_log.id,
                client_id_fk=u["client_id"],
                n_samples=u["n_samples"],
                local_loss=u.get("local_loss"),
                local_accuracy=u.get("local_accuracy"),
                epsilon_spent=u.get("epsilon_spent"),
            ))

        # Update session
        session_obj = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session_obj:
            session_obj.current_round = target_round
            if target_round >= APP_STATE.total_rounds:
                session_obj.status = "completed"

        db.add(Checkpoint(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            file_path=ckpt_path,
        ))

        db.commit()

        # Advance state
        APP_STATE.current_round = target_round
        APP_STATE.clear_updates()
        APP_STATE.round_start_time = time.time()

        logger.info(
            "Round %d complete | loss=%.4f acc=%.4f f1=%.4f ε=%.4f",
            target_round, metrics["loss"], metrics["accuracy"],
            metrics["f1"], APP_STATE.cumulative_epsilon,
        )


# ---------------------------------------------------------------------------
# Background straggler watchdog
# ---------------------------------------------------------------------------

def _straggler_watchdog() -> None:
    """
    Background thread: checks every 2 s and forces aggregation (or marks a
    stalled session failed if quorum cannot be met) once the round timeout elapses.
    """
    import time
    from trustfed.server.database import get_session_factory, get_engine
    Session = get_session_factory(get_engine())

    while True:
        time.sleep(2)
        if not APP_STATE.is_training_active():
            continue
        if APP_STATE.round_start_time is None:
            continue
        elapsed = time.time() - APP_STATE.round_start_time
        if elapsed >= FL_CONFIG.round_timeout_seconds:
            responded = APP_STATE.num_responded()
            registered = APP_STATE.num_registered()
            if responded > 0 and APP_STATE.has_quorum():
                logger.warning(
                    "Round timeout (%.1fs elapsed) — aggregating %d/%d clients.",
                    elapsed, responded, registered,
                )
                db = Session()
                try:
                    _try_aggregate(db, APP_STATE.round_start_time, timed_out=True)
                finally:
                    db.close()


threading.Thread(target=_straggler_watchdog, daemon=True).start()


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok", "timestamp": datetime.datetime.utcnow().isoformat()}


# -- Session management -----------------------------------------------------

@app.post("/session/start", dependencies=[Depends(verify_auth)])
def start_session(req: SessionStartRequest, db: Session = Depends(get_db)) -> dict:
    """Start a new federated learning session."""
    num_rounds = req.num_rounds or FL_CONFIG.num_rounds
    session = FLSession(name=req.name, status="running", total_rounds=num_rounds)
    db.add(session)
    db.commit()
    db.refresh(session)

    APP_STATE.session_id = session.id
    APP_STATE.session_name = req.name
    APP_STATE.current_round = 0
    APP_STATE.total_rounds = num_rounds
    APP_STATE.cumulative_epsilon = 0.0
    APP_STATE.latest_checkpoint = None
    APP_STATE.clear_updates()
    APP_STATE.round_start_time = time.time()
    with APP_STATE._lock:
        # Restore any previously dropped clients into active pool if they reconnect
        APP_STATE._dropped_clients.clear()

    # Reset global model for this new session (preserve already-registered clients)
    APP_STATE.aggregator = FedAvgAggregator()

    # Set expected clients from config (can be overridden per-session)
    APP_STATE.expected_clients = FL_CONFIG.num_clients

    logger.info("Session %d started: %s (%d rounds)", session.id, req.name, num_rounds)
    return {"session_id": session.id, "name": req.name, "num_rounds": num_rounds}


@app.get("/session/status", dependencies=[Depends(verify_auth)])
def session_status(db: Session = Depends(get_db)) -> dict:
    """Return current session status."""
    if APP_STATE.session_id is None:
        return {
            "status": "no_active_session",
            "num_registered_clients": APP_STATE.num_registered(),
        }
    session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
    return {
        "session_id": APP_STATE.session_id,
        "status": session.status if session else "unknown",
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "num_registered_clients": APP_STATE.num_registered(),
        "num_responded_this_round": APP_STATE.num_responded(),
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
    }


# -- Client registration ----------------------------------------------------

@app.post("/client/register", dependencies=[Depends(verify_auth)])
def register_client(req: RegisterRequest, db: Session = Depends(get_db)) -> dict:
    """Register a bank node with the orchestrator."""
    existing = db.query(ClientNode).filter_by(client_id=req.client_id).first()
    if existing:
        existing.last_seen = datetime.datetime.utcnow()
        existing.is_active = True
        db.commit()
    else:
        node = ClientNode(
            client_id=req.client_id,
            name=req.name or req.client_id,
            last_seen=datetime.datetime.utcnow(),
        )
        db.add(node)
        db.commit()

    APP_STATE.register_client(req.client_id)
    # Start the round clock the moment the first client registers
    if APP_STATE.round_start_time is None:
        APP_STATE.round_start_time = time.time()
    logger.info("Client registered: %s (total registered: %d)", req.client_id, APP_STATE.num_registered())
    return {"message": "registered", "client_id": req.client_id}


@app.get("/clients", dependencies=[Depends(verify_auth)])
def list_clients(db: Session = Depends(get_db)) -> dict:
    """List all registered clients."""
    nodes = db.query(ClientNode).filter_by(is_active=True).all()
    return {
        "clients": [
            {
                "client_id": n.client_id,
                "name": n.name,
                "last_seen": n.last_seen.isoformat() if n.last_seen else None,
            }
            for n in nodes
        ]
    }


# -- Model distribution -----------------------------------------------------

@app.get("/model/weights", dependencies=[Depends(verify_auth)])
def get_global_weights() -> dict:
    """
    Broadcast current global model weights to clients.
    Returns base64-encoded PyTorch state dict bytes.
    """
    weights_bytes = APP_STATE.aggregator.get_global_weights_bytes()
    return {
        "round": APP_STATE.current_round,
        "state_dict_b64": base64.b64encode(weights_bytes).decode("utf-8"),
        "is_training_active": APP_STATE.is_training_active(),
    }


# -- Client update reception ------------------------------------------------

@app.post("/model/update", dependencies=[Depends(verify_auth)])
def receive_update(
    req: UpdateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """
    Accept a privacy-protected parameter update from a client node.

    After storing the update, attempt FedAvg aggregation if quorum is met.
    """
    if not APP_STATE.is_training_active():
        raise HTTPException(status_code=400, detail="No active training session.")

    if req.round_number != APP_STATE.current_round + 1:
        raise HTTPException(
            status_code=400,
            detail=f"Stale update: expected round {APP_STATE.current_round + 1}, got {req.round_number}",
        )

    # Ensure sender is counted in registered clients
    APP_STATE.register_client(req.client_id)
    if APP_STATE.round_start_time is None:
        APP_STATE.round_start_time = time.time()

    # Store update
    APP_STATE.add_update(
        req.client_id,
        {
            "client_id": req.client_id,
            "state_dict_b64": req.state_dict_b64,
            "n_samples": req.n_samples,
            "local_loss": req.local_loss,
            "local_accuracy": req.local_accuracy,
            "epsilon_spent": req.epsilon_spent,
        },
    )

    # Update client last_seen
    node = db.query(ClientNode).filter_by(client_id=req.client_id).first()
    if node:
        node.last_seen = datetime.datetime.utcnow()
        db.commit()

    logger.info(
        "Update received from %s (round %d, %d samples, ε=%.4f)",
        req.client_id, req.round_number, req.n_samples,
        req.epsilon_spent or 0.0,
    )

    # Aggregate only when ALL registered clients have responded.
    # This prevents early aggregation that would lock out slower clients.
    if APP_STATE.all_clients_responded():
        logger.info(
            "All %d clients responded — triggering aggregation for round %d.",
            APP_STATE.num_registered(), req.round_number,
        )
        _try_aggregate(db, APP_STATE.round_start_time or time.time())

    return {
        "message": "update received",
        "responded": APP_STATE.num_responded(),
        "registered": APP_STATE.num_registered(),
        "quorum_met": APP_STATE.has_quorum(),
    }


# -- Metrics / monitoring ---------------------------------------------------

@app.get("/metrics/rounds", dependencies=[Depends(verify_auth)])
def get_round_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-round metrics for the current session."""
    if APP_STATE.session_id is None:
        return {"rounds": []}
    logs = (
        db.query(RoundLog)
        .filter_by(session_id=APP_STATE.session_id)
        .order_by(RoundLog.round_number)
        .all()
    )
    return {
        "session_id": APP_STATE.session_id,
        "rounds": [
            {
                "round": r.round_number,
                "loss": r.global_loss,
                "accuracy": r.global_accuracy,
                "f1": r.global_f1,
                "precision": r.global_precision,
                "recall": r.global_recall,
                "auc_roc": r.auc_roc,
                "clients": r.num_clients_participated,
                "cumulative_epsilon": r.cumulative_epsilon,
                "duration_s": r.duration_seconds,
                "checkpoint_path": r.checkpoint_path,
            }
            for r in logs
        ],
    }


@app.get("/metrics/summary", dependencies=[Depends(verify_auth)])
def get_summary(db: Session = Depends(get_db)) -> dict:
    """High-level dashboard summary."""
    status = "idle"
    if APP_STATE.session_id is not None:
        session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session and session.status in ("running", "completed", "failed", "idle"):
            status = session.status
        else:
            status = "running" if APP_STATE.is_training_active() else "completed"
    return {
        "session_id": APP_STATE.session_id,
        "session_name": APP_STATE.session_name,
        "status": status,
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
        "delta": DP_CONFIG.delta,
        "max_epsilon": DP_CONFIG.max_epsilon,
        "mechanism": DP_CONFIG.mechanism,
        "registered_clients": APP_STATE.num_registered(),
        "dropped_clients": APP_STATE.num_dropped(),
        "active_client_ids": APP_STATE.active_client_ids(),
        "dropped_client_ids": APP_STATE.dropped_client_ids(),
        "responded_this_round": APP_STATE.num_responded(),
        "is_training_active": APP_STATE.is_training_active(),
        "latest_checkpoint": APP_STATE.latest_checkpoint,
        "non_iid_partitions": APP_STATE.partitioner.client_data_summary(),
    }


@app.get("/metrics/clients", dependencies=[Depends(verify_auth)])
def get_client_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-client update history."""
    if APP_STATE.session_id is None:
        return {"clients": []}
    updates = (
        db.query(ClientUpdate)
        .join(RoundLog)
        .filter(RoundLog.session_id == APP_STATE.session_id)
        .all()
    )
    return {
        "clients": [
            {
                "client_id": u.client_id_fk,
                "round": u.round_log.round_number,
                "n_samples": u.n_samples,
                "local_loss": u.local_loss,
                "local_accuracy": u.local_accuracy,
                "epsilon_spent": u.epsilon_spent,
            }
            for u in updates
        ]
    }


@app.get("/metrics/export", dependencies=[Depends(verify_auth)])
def export_session_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
) -> Response:
    """
    Export complete session report (metadata, round metrics, per-client logs,
    checkpoints, and non-IID partition stats) as downloadable JSON or CSV.
    """
    import csv
    import json as json_lib

    summary = get_summary(db)
    rounds = get_round_metrics(db).get("rounds", [])
    client_logs = get_client_metrics(db).get("clients", [])

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "session_id", "session_name", "status", "round",
            "global_loss", "global_accuracy", "global_f1",
            "global_precision", "global_recall", "auc_roc",
            "clients_participated", "cumulative_epsilon", "duration_s",
            "checkpoint_path",
        ])
        for r in rounds:
            writer.writerow([
                summary.get("session_id"),
                summary.get("session_name"),
                summary.get("status"),
                r.get("round"),
                r.get("loss"),
                r.get("accuracy"),
                r.get("f1"),
                r.get("precision"),
                r.get("recall"),
                r.get("auc_roc"),
                r.get("clients"),
                r.get("cumulative_epsilon"),
                r.get("duration_s"),
                r.get("checkpoint_path"),
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.csv"
            },
        )

    report = {
        "generated_at": datetime.datetime.utcnow().isoformat(),
        "summary": summary,
        "rounds": rounds,
        "client_updates": client_logs,
    }
    return Response(
        content=json_lib.dumps(report, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.json"
        },
    )
