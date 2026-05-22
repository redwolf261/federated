"""
FastAPI WebSocket backend for the FL Observatory.
Wraps the existing FederatedSimulator and broadcasts live round metrics.

Run:
    .venv\\Scripts\\uvicorn.exe api_server:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("observatory")

# Store comparison errors for the /api/comparison/errors endpoint
_comparison_errors: list[dict] = []

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

WORKSPACE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE))

from flex_persona.config.experiment_config import ExperimentConfig
from flex_persona.config.training_config import TrainingConfig
from flex_persona.config.clustering_config import ClusteringConfig
from flex_persona.federated.simulator import FederatedSimulator
from flex_persona.utils.seed import set_global_seed

# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
app = FastAPI(title="FL Observatory API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# WebSocket connection manager
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
class ConnectionManager:
    def __init__(self) -> None:
        self._connections: dict[str, WebSocket] = {}
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> str:
        await ws.accept()
        cid = str(uuid.uuid4())[:8]
        async with self._lock:
            self._connections[cid] = ws
        return cid

    async def disconnect(self, cid: str) -> None:
        async with self._lock:
            self._connections.pop(cid, None)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        msg = json.dumps(payload)
        dead: list[str] = []
        async with self._lock:
            conns = dict(self._connections)
        for cid, ws in conns.items():
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(cid)
        for cid in dead:
            await self.disconnect(cid)


manager = ConnectionManager()

# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# Global experiment state
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
_experiment_state: dict[str, Any] = {
    "status": "idle",          # idle | running | done | error
    "current_round": 0,
    "total_rounds": 0,
    "history": [],
    "config": {},
    "error": None,
}
_stop_event = threading.Event()
_loop: asyncio.AbstractEventLoop | None = None


# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# Pydantic request model
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
class ExperimentRequest(BaseModel):
    experiment_name: str = "observatory_run"
    dataset_name: str = "cifar10"  # cifar10 | cifar100 (femnist requires parquet)
    num_clients: int = Field(default=5, ge=2, le=20)
    dirichlet_alpha: float = Field(default=0.1, gt=0.0)
    partition_mode: str = "dirichlet"
    random_seed: int = 42

    # Training
    rounds: int = Field(default=10, ge=1, le=200)
    local_epochs: int = Field(default=3, ge=1, le=20)
    cluster_aware_epochs: int = Field(default=2, ge=0, le=10)
    batch_size: int = Field(default=64, ge=8, le=512)
    learning_rate: float = Field(default=0.01, gt=0.0)
    weight_decay: float = Field(default=1e-5, ge=0.0)
    lambda_cluster: float = Field(default=0.1, ge=0.0)
    aggregation_mode: str = "prototype"   # prototype | fedavg | fedprox
    max_samples_per_client: int = Field(default=256, ge=32)

    # Clustering
    num_clusters: int = Field(default=3, ge=2, le=10)


def _build_config(req: ExperimentRequest) -> ExperimentConfig:
    cfg = ExperimentConfig(
        experiment_name=req.experiment_name,
        dataset_name=req.dataset_name,
        num_clients=req.num_clients,
        random_seed=req.random_seed,
        partition_mode=req.partition_mode,
        dirichlet_alpha=req.dirichlet_alpha,
    )
    cfg.training.rounds = req.rounds
    cfg.training.local_epochs = req.local_epochs
    cfg.training.cluster_aware_epochs = req.cluster_aware_epochs
    cfg.training.batch_size = req.batch_size
    cfg.training.learning_rate = req.learning_rate
    cfg.training.weight_decay = req.weight_decay
    cfg.training.lambda_cluster = req.lambda_cluster
    cfg.training.aggregation_mode = req.aggregation_mode
    cfg.training.max_samples_per_client = req.max_samples_per_client
    cfg.clustering.num_clusters = req.num_clusters
    if req.dataset_name == "femnist":
        cfg.model.num_classes = 62
    elif req.dataset_name == "cifar100":
        cfg.model.num_classes = 100
    elif req.dataset_name == "cifar10":
        cfg.model.num_classes = 10
    else:
        cfg.model.num_classes = 10

    # FedAvg / FedProx / MOON require all clients to share the same backbone
    # (state_dict keys must match for weight aggregation).
    # FLEX (prototype) supports heterogeneous backbones by default.
    if req.aggregation_mode in ("fedavg", "fedprox", "moon"):
        cfg.model.client_backbones = ["small_cnn"] * req.num_clients

    return cfg


# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# Blocking training thread ΓÇö runs simulator, pushes events
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
def _run_training(req: ExperimentRequest, loop: asyncio.AbstractEventLoop) -> None:
    global _experiment_state, _stop_event

    def emit(payload: dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(manager.broadcast(payload), loop)

    try:
        cfg = _build_config(req)
        cfg.validate()
        set_global_seed(cfg.random_seed)

        emit({"type": "experiment_init", "config": req.model_dump(), "total_rounds": cfg.training.rounds})

        simulator = FederatedSimulator(workspace_root=WORKSPACE, config=cfg)

        _experiment_state["status"] = "running"
        _experiment_state["total_rounds"] = cfg.training.rounds

        # Partition info for client cards
        bundles = simulator._client_bundles
        partition = {
            str(b.client_id): {
                "num_samples": int(b.num_samples),
                "class_distribution": {str(k): int(v) for k, v in b.class_histogram.items()},
            }
            for b in bundles
        }
        emit({"type": "partition_ready", "partition": partition})

        history = []
        for round_idx in range(1, cfg.training.rounds + 1):
            if _stop_event.is_set():
                break

            emit({"type": "round_start", "round": round_idx, "total": cfg.training.rounds})

            # Run one round
            state = simulator.run_round(round_idx)
            history.append(state)

            evaluation = state.metadata.get("evaluation", {})
            communication = state.metadata.get("communication", {})

            # Build similarity matrix payload (may be None for fedavg)
            sim_matrix: list[list[float]] = []
            if state.similarity_matrix is not None:
                try:
                    sim_matrix = state.similarity_matrix.tolist()
                except Exception:
                    pass

            cluster_assignments: list[int] = []
            if state.cluster_assignments is not None:
                try:
                    cluster_assignments = [int(x) for x in state.cluster_assignments.tolist()]
                except Exception:
                    pass

            # Client losses from local_metrics
            client_losses: dict[str, float] = {}
            client_local_loss: dict[str, float] = {}
            for cid, metrics in state.local_metrics.items():
                client_losses[str(cid)] = float(metrics.get("local_loss", 0.0))
                client_local_loss[str(cid)] = float(metrics.get("local_loss", 0.0))

            # Aggregation damage (norm of local - global, for fedavg only)
            agg_damage: dict[str, float] = {}
            fedavg_meta = state.metadata.get("fedavg", {})
            if fedavg_meta:
                global_norm = float(fedavg_meta.get("global_parameter_norm", 0.0))
                for cid, cnorm in fedavg_meta.get("client_parameter_norms", {}).items():
                    agg_damage[str(cid)] = abs(float(cnorm) - global_norm)

            payload = {
                "type": "round_metrics",
                "round": round_idx,
                "total": cfg.training.rounds,
                "mean_acc": float(evaluation.get("mean_client_accuracy", 0.0)),
                "worst_acc": float(evaluation.get("worst_client_accuracy", 0.0)),
                "p10_acc": float(evaluation.get("p10_client_accuracy", 0.0)),
                "client_accuracies": {
                    str(k): float(v)
                    for k, v in evaluation.get("client_accuracies", {}).items()
                },
                "client_losses": client_losses,
                "similarity_matrix": sim_matrix,
                "cluster_assignments": cluster_assignments,
                "aggregation_damage": agg_damage,
                "communication": {
                    "c2s_bytes": int(communication.get("round_client_to_server_bytes", 0)),
                    "s2c_bytes": int(communication.get("round_server_to_client_bytes", 0)),
                },
            }
            emit(payload)

            _experiment_state["current_round"] = round_idx
            _experiment_state["history"].append(payload)

        report = simulator.build_report(history)
        _experiment_state["status"] = "done"
        emit({"type": "experiment_done", "report": report})

    except Exception as exc:
        _experiment_state["status"] = "error"
        _experiment_state["error"] = str(exc)
        emit({"type": "error", "message": str(exc)})


# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# REST API
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@app.get("/api/status")
async def get_status() -> dict:
    return {
        "status": _experiment_state["status"],
        "current_round": _experiment_state["current_round"],
        "total_rounds": _experiment_state["total_rounds"],
        "ws_connections": len(manager._connections),
        "error": _experiment_state.get("error"),
    }


@app.get("/api/history")
async def get_history() -> dict:
    return {"history": _experiment_state["history"]}


@app.post("/api/experiment/start")
async def start_experiment(req: ExperimentRequest) -> dict:
    global _experiment_state, _stop_event, _loop

    if _experiment_state["status"] == "running":
        return {"ok": False, "message": "Experiment already running"}

    # Reset state
    _stop_event.clear()
    _experiment_state = {
        "status": "starting",
        "current_round": 0,
        "total_rounds": req.rounds,
        "history": [],
        "config": req.model_dump(),
        "error": None,
    }
    _loop = asyncio.get_event_loop()

    t = threading.Thread(target=_run_training, args=(req, _loop), daemon=True)
    t.start()

    return {"ok": True, "message": "Experiment started"}


@app.post("/api/experiment/stop")
async def stop_experiment() -> dict:
    _stop_event.set()
    _experiment_state["status"] = "idle"
    await manager.broadcast({"type": "experiment_stopped"})
    return {"ok": True}


@app.post("/api/experiment/reset")
async def reset_experiment() -> dict:
    _stop_event.set()
    _experiment_state.update({
        "status": "idle",
        "current_round": 0,
        "total_rounds": 0,
        "history": [],
        "error": None,
    })
    await manager.broadcast({"type": "experiment_reset"})
    return {"ok": True}



# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# Comparison endpoint ΓÇö runs FLEX ΓåÆ FedAvg ΓåÆ MOON sequentially
# ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
class ComparisonRequest(BaseModel):
    dataset_name: str = "femnist"
    num_clients: int = Field(default=6, ge=2, le=20)
    dirichlet_alpha: float = Field(default=0.1, gt=0.0)
    partition_mode: str = "dirichlet"
    random_seed: int = 42
    rounds: int = Field(default=15, ge=1, le=100)
    local_epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=64, ge=8, le=512)
    learning_rate: float = Field(default=0.01, gt=0.0)
    weight_decay: float = Field(default=1e-5, ge=0.0)
    lambda_cluster: float = Field(default=0.1, ge=0.0)
    max_samples_per_client: int = Field(default=256, ge=32)
    num_clusters: int = Field(default=3, ge=2, le=10)
    methods: list[str] = ["prototype", "fedavg", "moon"]
    fair_mode: bool = False  # if True, all methods use same backbone (pure algorithm comparison)


def _run_comparison(req: ComparisonRequest, loop: asyncio.AbstractEventLoop) -> None:
    """Run each method sequentially and emit comparison_* WS events."""
    global _experiment_state, _stop_event

    def emit(payload: dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(manager.broadcast(payload), loop)

    methods = req.methods
    emit({"type": "comparison_start", "methods": methods, "total_rounds": req.rounds})
    _experiment_state["status"] = "running"

    for method in methods:
        if _stop_event.is_set():
            break

        # Auto-tune per-method hyperparameters:
        # FedAvg/MOON need ΓëÑ5 local epochs (to converge before aggregation wipes progress)
        # and a lower LR (to avoid divergence that makes averaging counterproductive).
        # FLEX (prototype) uses user's exact settings ΓÇö no change.
        if method in ("fedavg", "fedprox", "moon"):
            effective_local_epochs = max(req.local_epochs, 5)
            effective_lr           = min(req.learning_rate, 0.005)
            effective_samples      = max(req.max_samples_per_client, 512)
        else:
            effective_local_epochs = req.local_epochs
            effective_lr           = req.learning_rate
            effective_samples      = req.max_samples_per_client

        method_req = ExperimentRequest(
            experiment_name=f"comparison_{method}",
            dataset_name=req.dataset_name,
            num_clients=req.num_clients,
            dirichlet_alpha=req.dirichlet_alpha,
            partition_mode=req.partition_mode,
            random_seed=req.random_seed,
            rounds=req.rounds,
            local_epochs=effective_local_epochs,
            cluster_aware_epochs=2 if method == "prototype" else 0,
            batch_size=req.batch_size,
            learning_rate=effective_lr,
            weight_decay=req.weight_decay,
            lambda_cluster=req.lambda_cluster,
            aggregation_mode=method,
            max_samples_per_client=effective_samples,
            num_clusters=req.num_clusters,
        )
        try:
            cfg = _build_config(method_req)
            # Fair mode: force identical backbone for all methods so only algorithm differs
            if req.fair_mode or method in ("fedavg", "fedprox", "moon"):
                cfg.model.client_backbones = ["small_cnn"] * req.num_clients
            cfg.validate()
            set_global_seed(cfg.random_seed)

            from flex_persona.federated.simulator import FederatedSimulator
            simulator = FederatedSimulator(workspace_root=WORKSPACE, config=cfg)

            history = []
            last_mean = 0.0
            last_worst = 0.0
            for round_idx in range(1, cfg.training.rounds + 1):
                if _stop_event.is_set():
                    break
                state = simulator.run_round(round_idx)
                history.append(state)
                evaluation = state.metadata.get("evaluation", {})
                mean_acc  = float(evaluation.get("mean_client_accuracy",  0.0))
                worst_acc = float(evaluation.get("worst_client_accuracy", 0.0))
                last_mean, last_worst = mean_acc, worst_acc
                emit({
                    "type":      "comparison_round",
                    "method":    method,
                    "round":     round_idx,
                    "total":     cfg.training.rounds,
                    "mean_acc":  mean_acc,
                    "worst_acc": worst_acc,
                })

            emit({
                "type":           "comparison_method_done",
                "method":         method,
                "final_mean_acc":  last_mean,
                "final_worst_acc": last_worst,
            })

        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("[comparison] %s FAILED:\n%s", method, tb)
            err_entry = {"method": method, "error": str(exc), "traceback": tb}
            _comparison_errors.append(err_entry)
            emit({"type": "comparison_error", "method": method, "message": str(exc)})
        finally:
            # Free memory before next method
            try:
                del simulator  # type: ignore[name-defined]
            except NameError:
                pass
            import gc; gc.collect()

    _experiment_state["status"] = "done"
    emit({"type": "comparison_done", "summary": {}})


@app.get("/api/comparison/errors")
async def get_comparison_errors() -> dict:
    return {"errors": _comparison_errors}


@app.post("/api/comparison/start")
async def start_comparison(req: ComparisonRequest) -> dict:
    global _experiment_state, _stop_event, _loop

    if _experiment_state["status"] == "running":
        return {"ok": False, "message": "An experiment is already running"}

    _stop_event.clear()
    _comparison_errors.clear()
    _experiment_state.update({
        "status": "running",
        "current_round": 0,
        "total_rounds": req.rounds,
        "history": [],
        "error": None,
    })
    _loop = asyncio.get_event_loop()
    t = threading.Thread(target=_run_comparison, args=(req, _loop), daemon=True)
    t.start()
    return {"ok": True, "message": f"Comparison started: {req.methods}"}


# ─────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    cid = await manager.connect(ws)
    # Send current state immediately on connect
    await ws.send_text(json.dumps({
        "type": "connected",
        "client_id": cid,
        "current_state": {
            "status": _experiment_state["status"],
            "current_round": _experiment_state["current_round"],
            "total_rounds": _experiment_state["total_rounds"],
        },
    }))
    try:
        while True:
            # Keep connection alive; all data is server-pushed
            await asyncio.wait_for(ws.receive_text(), timeout=30)
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        await manager.disconnect(cid)


# ═════════════════════════════════════════════════════════════════════════════
# FL Demo — CIFAR-10 Federated Ecosystem Endpoints
# ═════════════════════════════════════════════════════════════════════════════

import base64
import io
import pickle

import numpy as np
from fastapi import BackgroundTasks, UploadFile, File
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage

import flex_persona.demo.startup as _demo_startup

GENERATED = WORKSPACE / "generated_assets"
CHECKPOINTS = WORKSPACE / "checkpoints"
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def _ensure_ready():
    """Trigger startup pipeline on first request."""
    if not _demo_startup.is_ready():
        _demo_startup.initialise()


# ── Startup & Status ──────────────────────────────────────────────────────────

@app.on_event("startup")
async def _auto_init():
    """Kick off the FL ecosystem initialisation in a background thread."""
    import threading
    t = threading.Thread(target=_demo_startup.initialise, daemon=True)
    t.start()


@app.get("/api/demo/status")
async def demo_status():
    """Returns readiness state and configuration summary."""
    ready = _demo_startup.is_ready()
    if not ready:
        return {"ready": False, "message": "Initialising…"}
    inf = _demo_startup.get_inference()
    return {
        "ready": True,
        "mock_mode": inf.mock_mode if inf else True,
        "message": "Ecosystem ready" if inf and not inf.mock_mode else "Mock inference active (no checkpoints found)",
    }


# ── Client Ecosystem ──────────────────────────────────────────────────────────

@app.get("/api/demo/ecosystem")
async def demo_ecosystem():
    """Return full partition summary (client specs, class counts, gallery indices)."""
    _ensure_ready()
    partition = _demo_startup.get_partition()
    return partition.to_dict()


@app.get("/api/demo/client/{client_id}/gallery")
async def demo_client_gallery(client_id: str, n: int = 20):
    """Return gallery image IDs for a specific client."""
    _ensure_ready()
    partition = _demo_startup.get_partition()
    if client_id not in partition.all_clients():
        return JSONResponse(status_code=404, content={"error": f"Unknown client {client_id}"})
    idxs = partition.gallery_for_client(client_id, n=n)
    dataset = _demo_startup.get_dataset()
    return {
        "client_id": client_id,
        "gallery": [
            {"image_id": i, "label": dataset.get_class_name(i)}
            for i in idxs
        ],
    }


# ── Image Serving ─────────────────────────────────────────────────────────────

@app.get("/api/demo/image/{image_id}")
async def demo_image(
    image_id: int,
    corruption: str = "none",
    severity: float = 0.5,
    size: int = 128,
):
    """
    Serve a CIFAR-10 image by global index with optional corruption.
    size: output pixel size (upscaled from 32px for visibility).
    """
    _ensure_ready()
    dataset = _demo_startup.get_dataset()
    if image_id < 0 or image_id >= dataset.total_size:
        return JSONResponse(status_code=404, content={"error": "image_id out of range"})

    img = dataset.get_image(image_id)
    if corruption and corruption != "none":
        corruption_eng = _demo_startup.get_corruption()
        img = corruption_eng.apply(img, corruption, severity)

    img_out = img.resize((size, size), resample=PILImage.NEAREST)
    buf = io.BytesIO()
    img_out.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/demo/thumbnail/{filename}")
async def demo_thumbnail(filename: str):
    """Serve pre-generated thumbnail from generated_assets/thumbnails/."""
    p = GENERATED / "thumbnails" / filename
    if p.exists():
        return FileResponse(p)
    return JSONResponse(status_code=404, content={"error": "Not found"})


@app.get("/api/demo/assets/manifest")
async def demo_assets_manifest():
    """Return the generated_assets manifest (thumbnail filenames, gallery indices, class counts)."""
    _ensure_ready()
    p = GENERATED / "manifest.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


# ── Inference ─────────────────────────────────────────────────────────────────

class EcosystemInferRequest(BaseModel):
    image_id: int
    corruption: str = "none"
    severity: float = 0.5


@app.post("/api/demo/infer")
async def demo_infer(req: EcosystemInferRequest):
    """
    Core inference endpoint.
    Fetches image by ID, applies corruption, runs all 3 models, returns predictions + nearest-client.
    """
    _ensure_ready()
    dataset    = _demo_startup.get_dataset()
    inf_engine = _demo_startup.get_inference()
    corr_eng   = _demo_startup.get_corruption()
    emb_engine = _demo_startup.get_embedding()
    partition  = _demo_startup.get_partition()

    if req.image_id < 0 or req.image_id >= dataset.total_size:
        return JSONResponse(status_code=422, content={"error": "image_id out of range"})

    # Fetch + corrupt
    img = dataset.get_image(req.image_id)
    img_corrupted = corr_eng.apply(img, req.corruption, req.severity) if req.corruption != "none" else img

    # Inference
    preds = inf_engine.infer(img_corrupted)

    # Nearest client via embedding
    nearest_id, sim_score, all_scores = emb_engine.nearest_client(img_corrupted)
    nearest_spec = partition.get(nearest_id).spec

    # Ground-truth client (which partition does this image belong to?)
    ground_truth_client = _find_ground_truth_client(req.image_id, partition)

    # Cross-client failure detection
    failure_msg = _detect_failure(preds, nearest_id, partition)

    return {
        **preds,
        "image_id":    req.image_id,
        "true_label":  dataset.get_class_name(req.image_id),
        "corruption":  req.corruption,
        "severity":    req.severity,
        "nearest_client": {
            "id":          nearest_id,
            "label":       nearest_spec.label,
            "description": nearest_spec.description,
            "color":       nearest_spec.color,
            "sim_score":   round(sim_score, 4),
            "all_scores":  {k: round(v, 4) for k, v in all_scores.items()},
            "explanation": f"Similarity computed from feature embeddings vs client centroids.",
            "is_ood":      nearest_spec.is_ood,
        },
        "ground_truth_client": ground_truth_client,
        "cross_client_failure": failure_msg,
    }


def _find_ground_truth_client(image_id: int, partition) -> str:
    """Find which client partition owns this image (if any)."""
    for cid in partition.all_clients():
        p = partition.get(cid)
        if image_id in p.train_indices or image_id in p.eval_indices:
            return cid
    return "E"  # test set images default to OOD client


def _detect_failure(preds: dict, nearest_id: str, partition) -> str:
    """Detect if FedAvg shows cross-client confusion vs FLEX."""
    ANIMAL_CLASSES = {"cat", "dog", "deer", "horse", "bird", "frog"}
    VEHICLE_CLASSES = {"airplane", "automobile", "ship", "truck"}

    flex_pred   = preds.get("flex", {}).get("prediction", "")
    fedavg_pred = preds.get("fedavg", {}).get("prediction", "")
    flex_conf   = preds.get("flex", {}).get("confidence", 0.5)
    fedavg_conf = preds.get("fedavg", {}).get("confidence", 0.5)

    if nearest_id in ("A", "C") and fedavg_pred in VEHICLE_CLASSES and flex_pred in ANIMAL_CLASSES:
        return "FedAvg confused animal-dominant distribution with vehicle-heavy client due to weight averaging conflict."
    if nearest_id == "B" and fedavg_pred in ANIMAL_CLASSES and flex_pred in VEHICLE_CLASSES:
        return "FedAvg confused vehicle-heavy distribution with animal-heavy client due to gradient dilution."
    if nearest_id == "E" and fedavg_conf < 0.45 and flex_conf > 0.55:
        return "FedAvg collapsed on OOD input; FLEX maintained generalisation via specialised client representations."
    if fedavg_conf < flex_conf - 0.20:
        return f"FedAvg confidence ({round(fedavg_conf*100)}%) significantly lower than FLEX ({round(flex_conf*100)}%) — distribution shift penalty from destructive averaging."
    return ""


# ── Random Sample ─────────────────────────────────────────────────────────────

@app.get("/api/demo/random")
async def demo_random(client_id: str = "A"):
    """Return a random image_id from the specified client's training set."""
    _ensure_ready()
    partition = _demo_startup.get_partition()
    dataset   = _demo_startup.get_dataset()
    if client_id not in partition.all_clients():
        return JSONResponse(status_code=404, content={"error": f"Unknown client {client_id}"})
    p = partition.get(client_id)
    idx = int(np.random.choice(p.train_indices))
    return {"image_id": idx, "label": dataset.get_class_name(idx), "client_id": client_id}


# ── Playback / Training History ───────────────────────────────────────────────

@app.get("/api/demo/story")
async def demo_story():
    """Return full training log for round-by-round playback."""
    _ensure_ready()
    return _demo_startup.get_playback().full_log()


@app.get("/api/demo/story/round/{r}")
async def demo_story_round(r: int):
    """Return metrics for a specific training round."""
    _ensure_ready()
    data = _demo_startup.get_playback().round_data(r)
    if data is None:
        return JSONResponse(status_code=404, content={"error": f"Round {r} not found"})
    return data


# ── Nearest-Client (standalone endpoint) ──────────────────────────────────────

@app.get("/api/demo/nearest_client/{image_id}")
async def demo_nearest_client(image_id: int, corruption: str = "none", severity: float = 0.5):
    """Compute nearest federated client for a given image via embedding similarity."""
    _ensure_ready()
    dataset  = _demo_startup.get_dataset()
    corr_eng = _demo_startup.get_corruption()
    emb      = _demo_startup.get_embedding()
    partition = _demo_startup.get_partition()

    img = dataset.get_image(image_id)
    if corruption != "none":
        img = corr_eng.apply(img, corruption, severity)
    nearest_id, score, all_scores = emb.nearest_client(img)
    spec = partition.get(nearest_id).spec
    return {
        "nearest_client": nearest_id,
        "sim_score": round(score, 4),
        "all_scores": {k: round(v, 4) for k, v in all_scores.items()},
        "label": spec.label,
        "color": spec.color,
        "is_ood": spec.is_ood,
    }

