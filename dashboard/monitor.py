"""
TrustFed live CLI and web monitoring dashboard.

Polls the orchestrator's REST API and renders:
  - Terminal mode: Rich auto-refreshing metrics table + ASCII loss curve.
  - Web mode     : Responsive dark dashboard with live Chart.js curves,
                   non-IID partition breakdown, active/dropped client badges,
                   checkpoint status, and one-click JSON/CSV report downloads.

Usage
-----
    python dashboard/monitor.py                     # terminal dashboard
    python dashboard/monitor.py --web               # web dashboard on :8080
    python dashboard/monitor.py --interval 5        # CLI refresh every 5 s
"""
from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import requests
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trustfed.config import DP_CONFIG, SERVER_CONFIG

BASE_URL = f"http://{SERVER_CONFIG.host}:{SERVER_CONFIG.port}"
HEADERS = {"X-API-Key": SERVER_CONFIG.api_secret}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _get(path: str) -> dict:
    try:
        resp = requests.get(BASE_URL + path, headers=HEADERS, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def _get_raw(path: str) -> tuple[bytes, str, int]:
    try:
        resp = requests.get(BASE_URL + path, headers=HEADERS, timeout=10)
        return resp.content, resp.headers.get("content-type", "application/octet-stream"), resp.status_code
    except Exception as exc:
        return str(exc).encode("utf-8"), "text/plain", 502


# ---------------------------------------------------------------------------
# Rich terminal dashboard
# ---------------------------------------------------------------------------

def _build_header(summary: dict) -> Panel:
    status = summary.get("status", "idle")
    status_color = {
        "running": "green",
        "completed": "blue",
        "failed": "red",
        "idle": "yellow",
    }.get(status, "white")

    text = Text()
    text.append("TrustFed  ", style="bold cyan")
    text.append("Privacy-Preserving Federated Learning\n", style="dim")
    text.append(f"Session: {summary.get('session_id') or 'N/A'} ({summary.get('session_name', '-')})  ", style="bold")
    text.append(f"Round: {summary.get('current_round', 0)}/{summary.get('total_rounds', 0)}  ")
    text.append(f"Status: {status}", style=f"bold {status_color}")
    text.append(
        f"\nClients: {summary.get('registered_clients', 0)} active, "
        f"{summary.get('dropped_clients', 0)} dropped, "
        f"{summary.get('responded_this_round', 0)} responded this round"
    )
    eps = summary.get("cumulative_epsilon", 0.0)
    max_eps = summary.get("max_epsilon", DP_CONFIG.max_epsilon) or DP_CONFIG.max_epsilon
    eps_pct = eps / max_eps * 100
    text.append(f"\nCumulative ε = {eps:.4f}  δ = {summary.get('delta', DP_CONFIG.delta):.1e}  ")
    text.append(f"Budget used: {eps_pct:.1f}%", style="bold red" if eps_pct > 80 else "")
    return Panel(text, title="[bold]TrustFed Dashboard[/bold]", border_style="cyan")


def _build_metrics_table(rounds: list[dict]) -> Panel:
    table = Table(box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Round", style="bold", justify="right")
    table.add_column("Loss", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("AUC-ROC", justify="right")
    table.add_column("Clients", justify="right")
    table.add_column("ε (cumul.)", justify="right")
    table.add_column("Duration(s)", justify="right")

    for r in rounds[-15:]:
        table.add_row(
            str(r.get("round", "")),
            f"{r.get('loss', 0.0):.4f}",
            f"{r.get('accuracy', 0.0):.4f}",
            f"{r.get('f1', 0.0):.4f}",
            f"{r.get('precision', 0.0):.4f}",
            f"{r.get('recall', 0.0):.4f}",
            f"{r.get('auc_roc', 0.0):.4f}",
            str(r.get("clients", "")),
            f"{r.get('cumulative_epsilon', 0.0):.4f}",
            f"{r.get('duration_s', 0.0):.1f}",
        )
    return Panel(table, title="[bold]Round Metrics[/bold]", border_style="green")


def _build_ascii_loss_chart(rounds: list[dict]) -> Panel:
    if not rounds:
        return Panel("No data yet…", title="Loss Curve")
    losses = [r.get("loss", 0.0) for r in rounds]
    max_loss = max(losses) or 1.0
    height = 8
    width = min(len(losses), 50)
    chart_rows = []
    for row in range(height, 0, -1):
        threshold = max_loss * row / height
        line = "".join("█" if loss >= threshold else " " for loss in losses[-width:])
        chart_rows.append(f"{threshold:5.3f} │{line}")
    chart_rows.append("      └" + "─" * width)
    chart_rows.append("       Round →")
    return Panel("\n".join(chart_rows), title="[bold]Loss Curve[/bold]", border_style="yellow")


def run_terminal_dashboard(interval: int = 3) -> None:
    """Live refreshing terminal dashboard using Rich."""
    if not RICH_AVAILABLE:
        print("Install 'rich' and 'requests': pip install rich requests")
        sys.exit(1)

    console = Console()
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=9),
        Layout(name="metrics"),
        Layout(name="chart", size=12),
    )

    with Live(layout, refresh_per_second=1, console=console, screen=True):
        while True:
            summary = _get("/metrics/summary")
            rounds = _get("/metrics/rounds").get("rounds", [])

            layout["header"].update(_build_header(summary))
            layout["metrics"].update(_build_metrics_table(rounds))
            layout["chart"].update(_build_ascii_loss_chart(rounds))

            if summary.get("status") == "completed":
                time.sleep(interval)
                break
            time.sleep(interval)

    console.print("[bold green]Training session completed![/bold green]")


# ---------------------------------------------------------------------------
# Web Dashboard (FastAPI + Chart.js + JSON/CSV Export)
# ---------------------------------------------------------------------------

WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>TrustFed — Federated Fraud Detection Monitor</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0d1117; --card: #161b22; --panel: #21262d;
      --border: #30363d; --text: #c9d1d9; --muted: #8b949e;
      --blue: #58a6ff; --green: #3fb950; --amber: #e3b341; --red: #f85149;
    }
    * { box-sizing: border-box; }
    body {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: var(--bg); color: var(--text); margin: 0; padding: 20px;
    }
    .header {
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 16px;
    }
    h1 { color: var(--blue); margin: 0; font-size: 1.45em; }
    .actions { display: flex; gap: 10px; align-items: center; }
    .btn {
      background: var(--panel); color: var(--blue); border: 1px solid var(--border);
      padding: 7px 14px; border-radius: 6px; text-decoration: none; font-size: 0.85em; cursor: pointer;
    }
    .btn:hover { border-color: var(--blue); background: #292e36; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 8px; padding: 16px; margin-bottom: 16px;
    }
    .grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 10px;
    }
    .metric { background: var(--panel); border-radius: 6px; padding: 12px 14px; }
    .metric .val { font-size: 1.55em; font-weight: bold; color: var(--blue); }
    .metric .lbl { color: var(--muted); font-size: 0.78em; margin-top: 4px; }
    .badge {
      display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.85em; font-weight: bold;
    }
    .status-running { background: rgba(63,185,80,0.18); color: var(--green); }
    .status-completed { background: rgba(88,166,255,0.18); color: var(--blue); }
    .status-failed { background: rgba(248,81,73,0.18); color: var(--red); }
    .status-idle { background: rgba(227,179,65,0.18); color: var(--amber); }
    .charts-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }
    .chart-box { position: relative; height: 260px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88em; }
    th { background: var(--panel); padding: 8px; text-align: right; color: var(--blue); }
    th:first-child, td:first-child { text-align: left; }
    td { padding: 7px 8px; text-align: right; border-bottom: 1px solid var(--panel); }
    .eps-bar { height: 10px; background: var(--panel); border-radius: 5px; margin-top: 8px; overflow: hidden; }
    .eps-fill { height: 10px; background: linear-gradient(90deg, var(--green), var(--amber), var(--red)); transition: width 0.4s ease; }
    .meta-row { display: flex; flex-wrap: wrap; gap: 18px; color: var(--muted); font-size: 0.82em; margin-top: 10px; }
    .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>TrustFed — Privacy-Preserving Federated Fraud Detection</h1>
      <div class="meta-row" id="session-meta">Connecting to orchestrator…</div>
    </div>
    <div class="actions">
      <a class="btn" href="/export/json" download>Download JSON Report</a>
      <a class="btn" href="/export/csv" download>Download CSV Report</a>
    </div>
  </div>

  <div class="card">
    <div class="grid">
      <div class="metric"><div class="val" id="m-round">0/0</div><div class="lbl">Round</div></div>
      <div class="metric"><div class="val" id="m-eps">0.0000</div><div class="lbl">Cumulative ε</div></div>
      <div class="metric"><div class="val" id="m-reg">0</div><div class="lbl">Active Clients</div></div>
      <div class="metric"><div class="val" id="m-drop">0</div><div class="lbl">Dropped / Timed Out</div></div>
      <div class="metric"><div class="val" id="m-resp">0</div><div class="lbl">Responded (This Round)</div></div>
      <div class="metric"><div class="val"><span class="badge status-idle" id="m-status">idle</span></div><div class="lbl">Session Status</div></div>
    </div>
    <div style="margin-top: 12px;">
      <span id="eps-label" style="color: var(--muted); font-size: 0.85em;">Privacy budget: 0.0% used</span>
      <div class="eps-bar"><div class="eps-fill" id="eps-fill" style="width: 0%;"></div></div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="card">
      <h3 style="margin-top:0; color: var(--blue);">Loss, Accuracy &amp; F1 Over Rounds</h3>
      <div class="chart-box"><canvas id="perfChart"></canvas></div>
    </div>
    <div class="card">
      <h3 style="margin-top:0; color: var(--blue);">Cumulative Privacy Budget (ε) Growth</h3>
      <div class="chart-box"><canvas id="epsChart"></canvas></div>
    </div>
  </div>

  <div class="card">
    <h3 style="margin-top:0; color: var(--blue);">Round-by-Round Global Metrics</h3>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Round</th><th>Loss</th><th>Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th><th>AUC-ROC</th><th>Clients</th><th>ε (cumul.)</th><th>Duration</th></tr>
        </thead>
        <tbody id="rounds-body"></tbody>
      </table>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <h3 style="margin-top:0; color: var(--blue);">Non-IID Bank Data Shards</h3>
      <table>
        <thead><tr><th>Shard</th><th>Total</th><th>Legit</th><th>Fraud</th><th>Fraud %</th></tr></thead>
        <tbody id="shards-body"></tbody>
      </table>
    </div>
    <div class="card">
      <h3 style="margin-top:0; color: var(--blue);">Recent Per-Client Updates</h3>
      <table>
        <thead><tr><th>Client ID</th><th>Round</th><th>Samples</th><th>Local Loss</th><th>Local Acc</th><th>ε Spent</th></tr></thead>
        <tbody id="clients-body"></tbody>
      </table>
    </div>
  </div>

<script>
  let perfChart = null, epsChart = null;

  function initCharts() {
    if (typeof Chart === 'undefined') return;
    const commonOpts = {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#c9d1d9' } } },
      scales: {
        x: { ticks: { color: '#8b949e' }, grid: { color: '#21262d' } },
        y: { ticks: { color: '#8b949e' }, grid: { color: '#21262d' } }
      }
    };
    perfChart = new Chart(document.getElementById('perfChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          { label: 'Loss', data: [], borderColor: '#f85149', tension: 0.25 },
          { label: 'Accuracy', data: [], borderColor: '#3fb950', tension: 0.25 },
          { label: 'F1-Score', data: [], borderColor: '#58a6ff', tension: 0.25 }
        ]
      },
      options: commonOpts
    });
    epsChart = new Chart(document.getElementById('epsChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [{ label: 'Cumulative ε', data: [], borderColor: '#e3b341', backgroundColor: 'rgba(227,179,65,0.15)', fill: true, tension: 0.25 }]
      },
      options: commonOpts
    });
  }

  async function refresh() {
    try {
      const res = await fetch('/api/telemetry');
      const data = await res.json();
      const s = data.summary || {};
      const rounds = (data.rounds && data.rounds.rounds) || [];
      const clients = (data.clients && data.clients.clients) || [];

      if (s.error) {
        document.getElementById('session-meta').textContent = 'Orchestrator offline: ' + s.error;
        return;
      }

      const status = ['running','completed','failed','idle'].includes(s.status) ? s.status : 'idle';
      document.getElementById('m-round').textContent = `${s.current_round ?? 0}/${s.total_rounds ?? 0}`;
      const eps = Number(s.cumulative_epsilon || 0);
      const maxEps = Number(s.max_epsilon || 10.0);
      const epsPct = Math.min((eps / maxEps) * 100, 100);
      document.getElementById('m-eps').textContent = eps.toFixed(4);
      document.getElementById('m-reg').textContent = s.registered_clients ?? 0;
      document.getElementById('m-drop').textContent = s.dropped_clients ?? 0;
      document.getElementById('m-resp').textContent = s.responded_this_round ?? 0;

      const badge = document.getElementById('m-status');
      badge.textContent = status;
      badge.className = 'badge status-' + status;

      document.getElementById('eps-label').textContent =
        `Privacy budget: ${epsPct.toFixed(1)}% of ε_max=${maxEps} used (δ=${Number(s.delta || 1e-5).toExponential(1)}, mechanism=${s.mechanism || 'gaussian'})`;
      document.getElementById('eps-fill').style.width = `${epsPct.toFixed(1)}%`;

      document.getElementById('session-meta').textContent =
        `Session ID: ${s.session_id ?? 'None'} (${s.session_name ?? 'default'}) · Active: [${(s.active_client_ids || []).join(', ')}] · Dropped: [${(s.dropped_client_ids || []).join(', ')}] · Latest Checkpoint: ${s.latest_checkpoint || 'none'}`;

      document.getElementById('rounds-body').innerHTML = rounds.slice().reverse().slice(0, 20).map(r => `
        <tr>
          <td>${r.round}</td>
          <td>${Number(r.loss).toFixed(4)}</td>
          <td>${Number(r.accuracy).toFixed(4)}</td>
          <td>${Number(r.f1).toFixed(4)}</td>
          <td>${Number(r.precision).toFixed(4)}</td>
          <td>${Number(r.recall).toFixed(4)}</td>
          <td>${Number(r.auc_roc).toFixed(4)}</td>
          <td>${r.clients}</td>
          <td>${Number(r.cumulative_epsilon).toFixed(4)}</td>
          <td>${Number(r.duration_s).toFixed(1)}s</td>
        </tr>`).join('');

      const shards = s.non_iid_partitions || [];
      document.getElementById('shards-body').innerHTML = shards.map(sh => `
        <tr>
          <td>Shard ${sh.client_id}</td>
          <td>${sh.total_samples}</td>
          <td>${sh.legit}</td>
          <td>${sh.fraud}</td>
          <td>${(Number(sh.fraud_ratio) * 100).toFixed(2)}%</td>
        </tr>`).join('');

      document.getElementById('clients-body').innerHTML = clients.slice().reverse().slice(0, 15).map(c => `
        <tr>
          <td>${c.client_id}</td>
          <td>${c.round}</td>
          <td>${c.n_samples}</td>
          <td>${c.local_loss != null ? Number(c.local_loss).toFixed(4) : '-'}</td>
          <td>${c.local_accuracy != null ? Number(c.local_accuracy).toFixed(4) : '-'}</td>
          <td>${c.epsilon_spent != null ? Number(c.epsilon_spent).toFixed(4) : '0.0000'}</td>
        </tr>`).join('');

      if (perfChart && epsChart) {
        const labels = rounds.map(r => 'R' + r.round);
        perfChart.data.labels = labels;
        perfChart.data.datasets[0].data = rounds.map(r => r.loss);
        perfChart.data.datasets[1].data = rounds.map(r => r.accuracy);
        perfChart.data.datasets[2].data = rounds.map(r => r.f1);
        perfChart.update('none');

        epsChart.data.labels = labels;
        epsChart.data.datasets[0].data = rounds.map(r => r.cumulative_epsilon);
        epsChart.update('none');
      }
    } catch (e) {
      document.getElementById('session-meta').textContent = 'Dashboard fetch error: ' + e;
    }
  }

  initCharts();
  refresh();
  setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def run_web_dashboard(port: int = 8080) -> None:
    """Serve the interactive TrustFed web dashboard on ``port``."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse, Response
        import uvicorn
    except ImportError:
        print("Install FastAPI and Uvicorn.")
        sys.exit(1)

    dash_app = FastAPI(title="TrustFed Monitor")

    @dash_app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_HTML

    @dash_app.get("/api/telemetry")
    def telemetry() -> JSONResponse:
        return JSONResponse({
            "summary": _get("/metrics/summary"),
            "rounds": _get("/metrics/rounds"),
            "clients": _get("/metrics/clients"),
        })

    @dash_app.get("/export/{fmt}")
    def export_report(fmt: str) -> Response:
        fmt_clean = "csv" if fmt == "csv" else "json"
        content, ctype, code = _get_raw(f"/metrics/export?format={fmt_clean}")
        return Response(
            content=content,
            media_type=ctype,
            status_code=code,
            headers={"Content-Disposition": f"attachment; filename=trustfed_report.{fmt_clean}"},
        )

    print(f"Starting TrustFed web dashboard on http://localhost:{port}")
    uvicorn.run(dash_app, host="0.0.0.0", port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustFed Monitoring Dashboard")
    parser.add_argument("--web", action="store_true", help="Launch web dashboard instead of CLI")
    parser.add_argument("--web-port", type=int, default=8080, help="Web dashboard port")
    parser.add_argument("--interval", type=int, default=3, help="CLI refresh interval (seconds)")
    args = parser.parse_args()

    if args.web:
        run_web_dashboard(port=args.web_port)
    else:
        run_terminal_dashboard(interval=args.interval)


if __name__ == "__main__":
    main()
