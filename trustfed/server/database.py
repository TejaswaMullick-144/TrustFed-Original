"""
SQLAlchemy ORM models + session factory for TrustFed's SQLite/PostgreSQL backend.

Tables
------
- sessions       : One per federated training run.
- client_nodes   : Registered client nodes (banks).
- round_logs     : Per-round aggregation metrics and status.
- client_updates : Per-client upload record per round.
- checkpoints    : Filesystem paths of saved model checkpoints.
"""
from __future__ import annotations

import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from trustfed.config import SERVER_CONFIG


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""
    pass


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class FLSession(Base):
    """A single federated learning training session."""
    __tablename__ = "fl_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), nullable=False, default="default")
    status = Column(String(32), nullable=False, default="pending")  # pending|running|completed|failed
    total_rounds = Column(Integer, nullable=False, default=10)
    current_round = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    round_logs = relationship("RoundLog", back_populates="session", cascade="all, delete-orphan")
    checkpoints = relationship("Checkpoint", back_populates="session", cascade="all, delete-orphan")


class ClientNode(Base):
    """A registered client (bank) node."""
    __tablename__ = "client_nodes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    client_id = Column(String(64), unique=True, nullable=False)
    name = Column(String(128), nullable=True)
    is_active = Column(Boolean, default=True)
    registered_at = Column(DateTime, default=datetime.datetime.utcnow)
    last_seen = Column(DateTime, nullable=True)

    updates = relationship("ClientUpdate", back_populates="client", cascade="all, delete-orphan")


class RoundLog(Base):
    """Aggregated metrics logged after each federated round."""
    __tablename__ = "round_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("fl_sessions.id"), nullable=False)
    round_number = Column(Integer, nullable=False)
    global_loss = Column(Float, nullable=True)
    global_accuracy = Column(Float, nullable=True)
    global_f1 = Column(Float, nullable=True)
    global_precision = Column(Float, nullable=True)
    global_recall = Column(Float, nullable=True)
    auc_roc = Column(Float, nullable=True)
    num_clients_participated = Column(Integer, nullable=True)
    cumulative_epsilon = Column(Float, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    checkpoint_path = Column(String(256), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("FLSession", back_populates="round_logs")
    client_updates = relationship("ClientUpdate", back_populates="round_log", cascade="all, delete-orphan")


class ClientUpdate(Base):
    """Record of a single client's parameter upload in a round."""
    __tablename__ = "client_updates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    round_log_id = Column(Integer, ForeignKey("round_logs.id"), nullable=False)
    client_id_fk = Column(String(64), ForeignKey("client_nodes.client_id"), nullable=False)
    n_samples = Column(Integer, nullable=False, default=0)
    local_loss = Column(Float, nullable=True)
    local_accuracy = Column(Float, nullable=True)
    epsilon_spent = Column(Float, nullable=True)
    received_at = Column(DateTime, default=datetime.datetime.utcnow)

    round_log = relationship("RoundLog", back_populates="client_updates")
    client = relationship("ClientNode", back_populates="updates")


class Checkpoint(Base):
    """Filesystem reference for a saved model checkpoint."""
    __tablename__ = "checkpoints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("fl_sessions.id"), nullable=False)
    round_number = Column(Integer, nullable=False)
    file_path = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("FLSession", back_populates="checkpoints")


# ---------------------------------------------------------------------------
# Engine & session factory
# ---------------------------------------------------------------------------

def get_engine(database_url: Optional[str] = None):
    """Create the SQLAlchemy engine. SQLite gets ``check_same_thread=False``."""
    url = database_url or SERVER_CONFIG.database_url
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, connect_args=connect_args, echo=False)


def create_all_tables(engine=None) -> None:
    """Create all ORM tables (idempotent)."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(bind=engine)


def get_session_factory(engine=None) -> sessionmaker:
    """Return a configured sessionmaker bound to the engine."""
    if engine is None:
        engine = get_engine()
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


# ---------------------------------------------------------------------------
# Dependency injection helper (for FastAPI)
# ---------------------------------------------------------------------------

_engine = None
_SessionLocal = None


def init_db() -> None:
    """Initialise the database engine and create tables. Call once at startup."""
    global _engine, _SessionLocal
    _engine = get_engine()
    create_all_tables(_engine)
    _SessionLocal = get_session_factory(_engine)


def get_db() -> Session:
    """
    FastAPI dependency: yields a DB session and closes it after the request.
    Usage: ``db: Session = Depends(get_db)``
    """
    global _SessionLocal
    if _SessionLocal is None:
        init_db()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
