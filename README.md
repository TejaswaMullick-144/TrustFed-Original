# 🔒 TrustFed
### Privacy-Preserving Federated Learning for Financial Fraud Detection

TrustFed is a modular, decoupled **Federated Learning (FL) framework** that enables decentralized financial institutions (banks) to collaboratively train a PyTorch fraud-detection model **without sharing raw transaction data**. Privacy is enforced via **Local Differential Privacy** (per-step gradient clipping + calibrated Gaussian/Laplacian noise + cumulative $(\varepsilon, \delta)$ budget tracking) applied on each client node before any update leaves the institution.

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                     TrustFed Architecture                          │
│                                                                    │
│   ┌──────────┐   register/fetch   ┌──────────────────────────┐   │
│   │  Bank A  │ ──────────────────▶│                          │   │
│   │  (Node)  │ ◀────────────────── │   FastAPI Orchestrator   │   │
│   └──────────┘   DP update upload  │                          │   │
│                                    │  • Weighted FedAvg       │   │
│   ┌──────────┐                     │  • Straggler Watchdog    │   │
│   │  Bank B  │ ◀──────────────────▶│  • SQLite Persistence    │   │
│   │  (Node)  │                     │  • .pt Checkpointing     │   │
│   └──────────┘                     │  • REST + Export API     │   │
│                                    └──────────────────────────┘   │
│   ┌──────────┐                              │                      │
│   │  Bank C  │ ◀────────────────────────────┘                     │
│   │  (Node)  │                                                     │
│   └──────────┘                                                     │
│                                                                    │
│          ┌────────────────────────────────────┐                    │
│          │  Dashboard (CLI + Web Monitor)     │                    │
│          │  Chart.js curves, Non-IID shards,  │                    │
│          │  JSON/CSV session report download  │                    │
│          └────────────────────────────────────┘                    │
└────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
minor project/
├── trustfed/
│   ├── config.py                   # Centralised configuration (FL, DP, Data, Server)
│   ├── models/fraud_net.py         # PyTorch MLP for tabular fraud classification
│   ├── data/partitioner.py         # Non-IID Dirichlet partitioner + Dataset class
│   ├── privacy/dp_engine.py        # Gradient clipping, noise injection, ε/δ accounting
│   ├── client/
│   │   ├── node.py                 # ClientNode engine (register → fetch → train → DP → upload)
│   │   └── run_client.py           # CLI runner (supports --drop-after-round for dropout demos)
│   ├── server/
│   │   ├── aggregator.py           # Weighted FedAvg aggregation + .pt checkpointing
│   │   ├── database.py             # SQLAlchemy ORM (sessions, nodes, round_logs, checkpoints)
│   │   ├── orchestrator.py         # FastAPI orchestrator, straggler watchdog, export API
│   │   └── run_server.py           # Uvicorn server entrypoint
│   └── benchmarks/
│       └── compare_baselines.py    # Centralised vs. FL vs. TrustFed (3 DP noise regimes)
├── dashboard/monitor.py            # Live Rich CLI + Chart.js web monitor (:8080)
├── tests/
│   ├── test_trustfed.py            # Unit tests (FedAvg, DP, partitioner, FraudNet)
│   └── test_integration.py         # Integration tests (3-node lifecycle, dropout, benchmarks)
├── artifacts/benchmarks/           # Generated JSON, CSVs, and Matplotlib PNG figures
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Quickstart (3+ Bank Nodes, Windows PowerShell & Bash)

### 1. Install Dependencies

```powershell
# Activate virtual environment (Windows PowerShell)
.\env\Scripts\Activate.ps1
# Or create one: python -m venv env ; .\env\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

### 2. Start the FastAPI Orchestrator Server

Open **Terminal 1**:
```powershell
python -m trustfed.server.run_server
```
Swagger API docs will be available at **http://127.0.0.1:8000/docs**.

### 3. Launch 3 Bank Client Nodes (Non-IID Partitions)

Open **3 separate terminals** (one per bank):

**Terminal 2 (Alpha Bank — Non-IID Shard 0):**
```powershell
python -m trustfed.client.run_client --client-id bank_A --client-idx 0 --name "Alpha Bank"
```

**Terminal 3 (Beta Bank — Non-IID Shard 1):**
```powershell
python -m trustfed.client.run_client --client-id bank_B --client-idx 1 --name "Beta Bank"
```

**Terminal 4 (Gamma Bank — Non-IID Shard 2):**
```powershell
python -m trustfed.client.run_client --client-id bank_C --client-idx 2 --name "Gamma Bank"
```

> **Optional Dropout / Straggler Demo:** To simulate `bank_C` crashing mid-session after Round 2 while `bank_A` and `bank_B` continue after the round deadline, set a shorter timeout (e.g., `$env:FL_ROUND_TIMEOUT=15` on the server terminal) and launch Bank C with:
> ```powershell
> python -m trustfed.client.run_client --client-id bank_C --client-idx 2 --name "Gamma Bank" --drop-after-round 2
> ```

### 4. Start a Federated Training Session

**Terminal 5 (Windows PowerShell):**
```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:8000/session/start" `
  -Method POST `
  -Headers @{"X-API-Key"="trustfed-secret-2024"} `
  -ContentType "application/json" `
  -Body '{"name":"fraud_v1","num_rounds":10}' | Select-Object -ExpandProperty Content
```

*(macOS / Linux / Git Bash)*:
```bash
curl -X POST http://127.0.0.1:8000/session/start \
  -H "X-API-Key: trustfed-secret-2024" \
  -H "Content-Type: application/json" \
  -d '{"name":"fraud_v1","num_rounds":10}'
```

### 5. Monitor Live Telemetry (`localhost:8080`)

**Terminal 6 (Web Dashboard with Chart.js & JSON/CSV Export):**
```powershell
python dashboard/monitor.py --web --web-port 8080
```
Open **http://localhost:8080** in your browser to view:
- Live Loss, Accuracy, F1-Score, and Cumulative $\varepsilon$ growth charts
- Active vs. Dropped/Timed-out client status and latest `.pt` checkpoint path
- Non-IID bank shard sizes & fraud ratios
- **Download JSON Report** / **Download CSV Report** buttons

*(Or run the live Rich terminal view)*:
```powershell
python dashboard/monitor.py --interval 3
```

### 6. Run Baseline & Privacy–Utility Benchmarks

```powershell
python -m trustfed.benchmarks.compare_baselines --rounds 8 --num-clients 3
```

This evaluates **Centralised (Pooled)** vs. **FL (`FedAvg`, no DP)** vs. **TrustFed (`FedAvg` + Local DP)** across three noise multipliers ($\sigma \in \{0.6, 1.1, 2.0\}$ at $\delta = 10^{-5}$) and exports:
- `artifacts/benchmarks/baseline_comparison.json`
- `artifacts/benchmarks/baseline_comparison.csv`
- `artifacts/benchmarks/round_metrics.csv`
- `artifacts/benchmarks/accuracy_f1_rounds.png`
- `artifacts/benchmarks/privacy_utility_tradeoff.png`

### 7. Run Automated Unit & Integration Tests

```powershell
python -m pytest tests/ -v --tb=short
```

---

## Viva Technical Notes

### 1. Why Apply Differential Privacy Locally at the Client Before Transmission?
In standard Federated Learning without DP, sharing raw local model weights or unperturbed gradients still leaks sensitive information about the underlying training records. An adversary eavesdropping on the wire—or an **honest-but-curious orchestrator server**—can mount **gradient inversion / reconstruction attacks** or **membership inference attacks** (determining whether a specific high-value customer transaction was in a bank's training batch).
By clipping gradients to $L_2$-norm $C$ (`clip_grad_norm_`) and injecting calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$ **inside each bank node before serialization and HTTP upload**, raw gradients never cross institutional boundaries. Even if the server or network is compromised, every individual transaction's contribution is mathematically obscured within $(\varepsilon, \delta)$-DP guarantees.

### 2. Why Is a Neutral Orchestrator Needed When Training Runs Locally at Each Bank?
Competing financial institutions cannot expose customer records, internal network topologies, or direct peer-to-peer endpoints to each other. A neutral orchestrator solves four systems problems without seeing raw data:
1. **Decoupled Coordination & Discovery:** Banks only authenticate with one central API endpoint (`X-API-Key`), eliminating $O(N^2)$ peer trust/mesh management.
2. **Round Synchronization & Weighted `FedAvg`:** Ensures all participating nodes train from a consistent global state $w_t$ and computes sample-weighted averaging $w_{t+1} = \sum_k \frac{n_k}{N_t} w_{t+1}^{(k)}$.
3. **Fault Tolerance & Straggler Watchdog:** Handles real-world institutional dropouts cleanly—if a bank stalls past `FL_ROUND_TIMEOUT`, the server checks `min_client_fraction` quorum, marks the straggler dropped, and advances safely without stalling the consortium.
4. **Central Checkpointing & Privacy Auditing:** Persists `.pt` global checkpoints, per-round evaluation metrics, and cumulative $\varepsilon$ expenditure in SQLite/PostgreSQL for regulatory compliance and reproducibility.

### 3. Exact Privacy Budget ($\varepsilon, \delta$) Accounting Method
TrustFed computes per-round privacy loss in [`trustfed/privacy/dp_engine.py`](trustfed/privacy/dp_engine.py) using the **analytic Gaussian mechanism bound** over $T$ local mini-batch gradient steps with sampling rate $q = \text{batch\_size} / n_k$, noise multiplier $\sigma$, and failure probability $\delta = 10^{-5}$:

$$\varepsilon_{\text{round}} = \frac{q}{\sigma}\sqrt{2T \ln\left(\frac{1}{\delta}\right)} + T \cdot \frac{q^2}{2\sigma^2}$$

Across $R$ federated rounds, cumulative privacy loss is tracked via **sequential composition**:

$$\varepsilon_{\text{total}} = \sum_{r=1}^{R} \varepsilon_{\text{round}}^{(r)}$$

*(Note: Sequential composition is simple, transparent, and conservative; in larger multi-hundred-round deployments, tighter accountants such as Rényi Differential Privacy (RDP) / Moments Accountant can drop into `DPEngine.compute_round_epsilon` to yield tighter bounds at the same $\sigma$.)*

---

## Configuration Reference

All defaults in [`trustfed/config.py`](trustfed/config.py) are overridable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `FL_NUM_ROUNDS` | `10` | Total federated rounds |
| `FL_LOCAL_EPOCHS` | `3` | Local epochs per round |
| `FL_BATCH_SIZE` | `64` | Local mini-batch size |
| `FL_MIN_CLIENT_FRACTION` | `0.5` | Minimum quorum fraction for straggler rounds |
| `FL_ROUND_TIMEOUT` | `120` | Seconds before straggler watchdog triggers |
| `FL_NUM_CLIENTS` | `3` | Number of non-IID bank partitions |
| `DP_MAX_GRAD_NORM` | `1.0` | Gradient clipping norm $C$ |
| `DP_NOISE_MULTIPLIER` | `1.1` | Gaussian noise multiplier $\sigma$ |
| `DP_DELTA` | `1e-5` | Privacy failure probability $\delta$ |
| `DP_MAX_EPSILON` | `10.0` | Hard cumulative $\varepsilon$ budget cap |
| `DATA_DIRICHLET_ALPHA` | `0.5` | Non-IID Dirichlet skew (lower = more skewed) |

---

## License

MIT License.
