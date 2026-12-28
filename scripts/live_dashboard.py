#!/usr/bin/env python3
"""Live tracking dashboard GUI for CerebroSpheroid V6 Spot TPU runs.

Serves a self-contained dark mission-control web UI at http://127.0.0.1:8787
that polls the active TPU VM log over SSH in a background thread and parses
the canonical V5LogTracker schema in real time.

Usage:
    python3 scripts/live_dashboard.py \
        --vm cerebro-v6-micro-v6e4 \
        --zone europe-west4-a \
        --log-path ~/work/cerebro_v6/logs/v6_micro_25b.log \
        --port 8787
"""

from __future__ import annotations

import argparse
import ast
import http.server
import json
import re
import socketserver
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, List

MAIN_RE = re.compile(
    r"\[Step\s+(?P<step>\d+)/(?P<total>\d+)\]\s+\[(?P<phase>[^\]]+)\]\s+"
    r"RealTok:\s+(?P<tok_b>[\d.]+)B/(?P<tgt_b>[\d.]+)B\s+\(\s*(?P<pct>[\d.]+)%\).*?"
    r"ETA:\s+(?P<eta>[\d.]+)h\s+\|\s+"
    r"Loss:\s+(?P<loss>[\d.]+)\s+\|\s+"
    r"Steps/s:\s+(?P<sps>[\d.]+)\s+\(\s*(?P<ms>[\d.]+)\s+ms\)\s+\|\s+"
    r"Tok/s:\s+(?P<tps>[\d,]+)\s+\|\s+"
    r"Host RSS:\s+(?P<rss>[\d.]+)\s+GB\s+\|\s+"
    r"(?:HBM:\s+(?P<hbm_u>[\d.]+)/(?P<hbm_l>[\d.]+)\s+GB\s+\|\s+)?"
    r"LR:\s+(?P<lr>[\deE.+\-]+)"
    r"(?:.*?\|\s+C:\s+(?P<c>\d+))?"
    r"(?:.*?\|\s+DC:\s+(?P<dc>[\d.]+)x)?"
    r"(?:.*?\|\s+Engram:\s+(?P<es>\d+)s/\s*(?P<eu>[\d.]+)%)?"
    r"(?:.*?\|\s+P:\s+(?P<p>\d+))?"
    r"(?:.*?\|\s+EG:\s+(?P<eg>\[[^\]]+\]))?"
)

DIAG_RE = re.compile(
    r"GradNorm:\s+(?P<gn>[\d.]+)\s+\(Clip:\s+(?P<clip>[\d.]+)%\)\s+\|\s+"
    r"Skips:\s+(?P<skips>\d+)\s+\|\s+"
    r"SCMER:\s+(?P<scmer>[\d.]+).*?"
    r"WallAvg:\s+(?P<wall>[\d,]+)\s+tok/s"
)

STATE: Dict[str, Any] = {
    "updated_at": None,
    "status": "starting",
    "error": None,
    "vm": "",
    "zone": "",
    "log_path": "",
    "pid_info": "",
    "rows": [],
    "events": [],
    "raw_tail": "",
    "bioflo": None,
}
LOCK = threading.Lock()


def parse_log(text: str) -> tuple[List[Dict[str, Any]], List[str]]:
    lines = text.splitlines()
    rows: List[Dict[str, Any]] = []
    events: List[str] = []
    pending: Dict[str, Any] | None = None

    for line in lines:
        if "Grew Engram" in line or "Skipping duplicate" in line or "Completed ->" in line or "Synced ->" in line:
            events.append(line.strip())
        m = MAIN_RE.search(line)
        if m:
            eg_list: List[float] = []
            if m.group("eg"):
                try:
                    eg_list = [round(float(x), 4) for x in ast.literal_eval(m.group("eg"))]
                except Exception:
                    eg_list = []
            pending = {
                "step": int(m.group("step")),
                "total": int(m.group("total")),
                "tok_b": float(m.group("tok_b")),
                "tgt_b": float(m.group("tgt_b")),
                "pct": float(m.group("pct")),
                "loss": float(m.group("loss")),
                "sps": float(m.group("sps")),
                "ms": float(m.group("ms")),
                "tps": int(m.group("tps").replace(",", "")),
                "rss": float(m.group("rss")),
                "hbm_u": float(m.group("hbm_u")) if m.group("hbm_u") else 0.0,
                "hbm_l": float(m.group("hbm_l")) if m.group("hbm_l") else 0.0,
                "lr": float(m.group("lr")),
                "c": int(m.group("c")) if m.group("c") else 0,
                "dc": float(m.group("dc")) if m.group("dc") else 0.0,
                "engram_shards": int(m.group("es")) if m.group("es") else 0,
                "engram_util": float(m.group("eu")) if m.group("eu") else 0.0,
                "prefix": int(m.group("p")) if m.group("p") else 0,
                "eg": eg_list,
                "gn": 0.0,
                "clip": 0.0,
                "skips": 0,
                "scmer": 0.0,
                "wall": 0,
            }
            rows.append(pending)
            continue
        if pending is not None:
            d = DIAG_RE.search(line)
            if d:
                pending["gn"] = float(d.group("gn"))
                pending["clip"] = float(d.group("clip"))
                pending["skips"] = int(d.group("skips"))
                pending["scmer"] = float(d.group("scmer"))
                pending["wall"] = int(d.group("wall").replace(",", ""))
                pending = None
    return rows, events[-25:]


def poll_loop(vm: str, zone: str, log_path: str, model: str, interval: int) -> None:
    bioflo_tick = 0
    while True:
        try:
            cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "ssh", vm,
                f"--zone={zone}",
                f"--command=cat {log_path} 2>/dev/null | tail -n 1200; echo '___PID___'; pgrep -af train_v6_tpu_v6e.py | head -n 2",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
            if res.returncode == 0 and res.stdout:
                parts = res.stdout.split("___PID___", 1)
                log_txt = parts[0]
                pid_txt = parts[1].strip() if len(parts) > 1 else ""
                rows, events = parse_log(log_txt)
                tail_lines = "\n".join(log_txt.splitlines()[-40:])
                with LOCK:
                    STATE["rows"] = rows
                    STATE["events"] = events
                    STATE["raw_tail"] = tail_lines
                    STATE["pid_info"] = pid_txt
                    STATE["status"] = "running" if pid_txt else "stopped"
                    STATE["error"] = None
                    STATE["updated_at"] = time.strftime("%H:%M:%S")
            else:
                with LOCK:
                    STATE["error"] = (res.stderr or "SSH returned non-zero").strip()[-240:]
                    STATE["status"] = "ssh_error"
                    STATE["updated_at"] = time.strftime("%H:%M:%S")
        except Exception as exc:
            with LOCK:
                STATE["error"] = str(exc)
                STATE["status"] = "error"
                STATE["updated_at"] = time.strftime("%H:%M:%S")

        if bioflo_tick % 4 == 0:
            try:
                url = f"https://bioflo.in/api/cerebro/sync.php?action=status&model={model}"
                req = urllib.request.Request(url, headers={"User-Agent": "cerebro-gui/1.0"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    m_info = (data.get("manifest") or {}).get(f"{model}_latest")
                    with LOCK:
                        STATE["bioflo"] = m_info
            except Exception:
                pass
        bioflo_tick += 1
        time.sleep(interval)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CerebroSpheroid V6 Live TPU Mission Control</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #070b14; --card: #0f172a; --border: #1e293b;
    --text: #f1f5f9; --muted: #94a3b8;
    --cyan: #38bdf8; --emerald: #10b981; --amber: #f59e0b;
    --purple: #a78bfa; --rose: #fb7185;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: Inter, system-ui, sans-serif; padding: 20px; }
  .wrap { max-width: 1400px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }
  h1 { font-size: 1.45rem; background: linear-gradient(90deg, var(--cyan), var(--purple)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .sub { color: var(--muted); font-size: 0.85rem; margin-top: 3px; }
  .pill { padding: 6px 14px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; background: rgba(16,185,129,.15); color: #34d399; border: 1px solid rgba(16,185,129,.35); }
  .pill.warn { background: rgba(245,158,11,.15); color: #fbbf24; border-color: rgba(245,158,11,.35); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; }
  .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .val { font-size: 1.5rem; font-weight: 700; margin-top: 4px; }
  .meta { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
  .bar-bg { height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 8px; }
  .bar-fg { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--emerald)); width: 0%; transition: width .5s; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .chart-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; height: 290px; display: flex; flex-direction: column; }
  .chart-title { font-size: 0.85rem; color: var(--muted); margin-bottom: 8px; font-weight: 600; }
  .chart-box { flex: 1; position: relative; min-height: 0; }
  pre { background: #04070d; border: 1px solid var(--border); border-radius: 12px; padding: 12px; font-size: 0.74rem; color: #cbd5e1; max-height: 280px; overflow: auto; white-space: pre-wrap; word-break: break-all; }
  .events { font-size: 0.78rem; color: #93c5fd; margin-top: 6px; line-height: 1.5; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>CerebroSpheroid V6 Live TPU Tracker</h1>
      <div class="sub" id="subtitle">Connecting...</div>
    </div>
    <div class="pill" id="statusPill">CONNECTING</div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="label">Progress</div>
      <div class="val" id="kpiStep">—</div>
      <div class="meta" id="kpiTok">—</div>
      <div class="bar-bg"><div class="bar-fg" id="progBar"></div></div>
    </div>
    <div class="card">
      <div class="label">Throughput & Real ETA</div>
      <div class="val" id="kpiTps" style="color:var(--cyan)">—</div>
      <div class="meta" id="kpiEta">—</div>
    </div>
    <div class="card">
      <div class="label">Loss & SCMER</div>
      <div class="val" id="kpiLoss" style="color:var(--emerald)">—</div>
      <div class="meta" id="kpiScmer">—</div>
    </div>
    <div class="card">
      <div class="label">Growable Engram</div>
      <div class="val" id="kpiEngram" style="color:var(--purple)">—</div>
      <div class="meta" id="kpiDC">—</div>
    </div>
    <div class="card">
      <div class="label">Hardware & Stability</div>
      <div class="val" id="kpiHbm" style="color:var(--amber)">—</div>
      <div class="meta" id="kpiDiag">—</div>
    </div>
    <div class="card">
      <div class="label">bioflo.in Cloud Backup</div>
      <div class="val" id="kpiCloud" style="font-size:1.25rem">—</div>
      <div class="meta" id="kpiCloudMeta">—</div>
    </div>
  </div>

  <div class="charts">
    <div class="chart-card"><div class="chart-title">Loss vs Step (steady descent)</div><div class="chart-box"><canvas id="lossChart"></canvas></div></div>
    <div class="chart-card"><div class="chart-title">Throughput (tok/s) & GradNorm</div><div class="chart-box"><canvas id="tpsChart"></canvas></div></div>
    <div class="chart-card"><div class="chart-title">SCMER Embedding Regularizer & Engram Utilization (%)</div><div class="chart-box"><canvas id="scmerChart"></canvas></div></div>
    <div class="chart-card"><div class="chart-title">Growable Engram Per-Shell Gates (Shell 0..7, target mean 0.10)</div><div class="chart-box"><canvas id="egChart"></canvas></div></div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="label">Recent Events</div>
    <div class="events" id="events">No shard growth or sync events yet.</div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:8px">Live Log Tail</div>
    <pre id="rawLog">Waiting for first poll...</pre>
  </div>
</div>

<script>
const mkLine = (id, datasets, yOpts={}) => new Chart(document.getElementById(id), {
  type: 'line',
  data: { labels: [], datasets },
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: '#64748b', maxTicksLimit: 8 }, grid: { color: 'rgba(148,163,184,0.08)' } },
      y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' }, ...yOpts }
    }
  }
});

const lossChart = mkLine('lossChart', [
  { label: 'Loss', data: [], borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,.12)', tension: 0.25, pointRadius: 2, fill: true }
]);
const tpsChart = new Chart(document.getElementById('tpsChart'), {
  type: 'line',
  data: { labels: [], datasets: [
    { label: 'Tok/s', data: [], borderColor: '#38bdf8', tension: 0.2, pointRadius: 1.5, yAxisID: 'y' },
    { label: 'GradNorm', data: [], borderColor: '#f59e0b', tension: 0.2, pointRadius: 1.5, yAxisID: 'y1' },
  ]},
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: '#64748b', maxTicksLimit: 8 }, grid: { color: 'rgba(148,163,184,0.08)' } },
      y: { position: 'left', ticks: { color: '#38bdf8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
      y1: { position: 'right', ticks: { color: '#f59e0b' }, grid: { drawOnChartArea: false } },
    }
  }
});
const scmerChart = new Chart(document.getElementById('scmerChart'), {
  type: 'line',
  data: { labels: [], datasets: [
    { label: 'SCMER', data: [], borderColor: '#a78bfa', tension: 0.2, pointRadius: 1.5, yAxisID: 'y' },
    { label: 'Engram Util %', data: [], borderColor: '#fb7185', tension: 0.2, pointRadius: 1.5, yAxisID: 'y1' },
  ]},
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: '#64748b', maxTicksLimit: 8 }, grid: { color: 'rgba(148,163,184,0.08)' } },
      y: { position: 'left', ticks: { color: '#a78bfa' }, grid: { color: 'rgba(148,163,184,0.08)' } },
      y1: { position: 'right', ticks: { color: '#fb7185' }, grid: { drawOnChartArea: false }, min: 0, max: 100 },
    }
  }
});
const egChart = new Chart(document.getElementById('egChart'), {
  type: 'bar',
  data: { labels: ['S0','S1','S2','S3','S4','S5','S6','S7'], datasets: [
    { label: 'Gate (sigmoid)', data: [], backgroundColor: '#a78bfa' }
  ]},
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      y: { min: 0, max: 0.5, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } }
    }
  }
});

async function refresh() {
  try {
    const r = await fetch('/api/metrics');
    const d = await r.json();
    const pill = document.getElementById('statusPill');
    pill.textContent = (d.status || 'unknown').toUpperCase() + (d.updated_at ? ' · ' + d.updated_at : '');
    pill.className = 'pill' + (d.status === 'running' ? '' : ' warn');
    document.getElementById('subtitle').textContent = `${d.vm} (${d.zone}) · ${d.log_path}` + (d.error ? ` · ERR: ${d.error}` : '');

    if (d.bioflo) {
      document.getElementById('kpiCloud').textContent = `Step ${Number(d.bioflo.step).toLocaleString()}`;
      document.getElementById('kpiCloudMeta').textContent = `Loss ${Number(d.bioflo.loss).toFixed(4)} · ${(d.bioflo.size_bytes/1024/1024).toFixed(1)} MB · ${d.bioflo.updated_at.slice(11,19)} UTC`;
    }

    const rows = d.rows || [];
    if (rows.length > 0) {
      const last = rows[rows.length - 1];
      document.getElementById('kpiStep').textContent = `${last.step.toLocaleString()} / ${last.total.toLocaleString()}`;
      document.getElementById('kpiTok').textContent = `${last.tok_b.toFixed(3)}B / ${last.tgt_b.toFixed(2)}B (${last.pct.toFixed(2)}%)`;
      document.getElementById('progBar').style.width = `${Math.min(100, Math.max(0.5, last.pct))}%`;

      const steady = rows.slice(-10).filter(x => x.tps > 50000);
      const avgTps = steady.length ? Math.round(steady.reduce((a, b) => a + b.tps, 0) / steady.length) : last.tps;
      const remTok = Math.max(0, (last.tgt_b - last.tok_b) * 1e9);
      const etaH = avgTps > 0 ? remTok / avgTps / 3600 : 0;
      document.getElementById('kpiTps').textContent = `${avgTps.toLocaleString()} tok/s`;
      document.getElementById('kpiEta').textContent = `${last.sps.toFixed(2)} st/s (${last.ms.toFixed(1)} ms) · Real ETA ${etaH.toFixed(1)}h`;

      document.getElementById('kpiLoss').textContent = last.loss.toFixed(4);
      document.getElementById('kpiScmer').textContent = `SCMER ${last.scmer.toFixed(4)} · LR ${last.lr.toExponential(2)} · C=${last.c} P=${last.prefix}`;

      document.getElementById('kpiEngram').textContent = `${last.engram_shards} Shard${last.engram_shards===1?'':'s'} · ${last.engram_util.toFixed(1)}%`;
      document.getElementById('kpiDC').textContent = `H-Net DC ${last.dc.toFixed(2)}x`;

      document.getElementById('kpiHbm').textContent = `${last.hbm_u.toFixed(1)} / ${last.hbm_l.toFixed(1)} GB`;
      document.getElementById('kpiDiag').textContent = `RSS ${last.rss.toFixed(1)} GB · GN ${last.gn.toFixed(2)} · Clip ${last.clip.toFixed(0)}% · Skips ${last.skips}`;

      const labels = rows.map(x => x.step);
      lossChart.data.labels = labels; lossChart.data.datasets[0].data = rows.map(x => x.loss); lossChart.update();
      tpsChart.data.labels = labels; tpsChart.data.datasets[0].data = rows.map(x => x.tps); tpsChart.data.datasets[1].data = rows.map(x => x.gn); tpsChart.update();
      scmerChart.data.labels = labels; scmerChart.data.datasets[0].data = rows.map(x => x.scmer); scmerChart.data.datasets[1].data = rows.map(x => x.engram_util); scmerChart.update();
      if (last.eg && last.eg.length) {
        egChart.data.labels = last.eg.map((_, i) => `S${i}`);
        egChart.data.datasets[0].data = last.eg;
        egChart.update();
      }
    }
    if (d.events && d.events.length) {
      document.getElementById('events').innerHTML = d.events.slice(-8).reverse().map(e => `• ${e}`).join('<br/>');
    }
    document.getElementById('rawLog').textContent = d.raw_tail || 'No log data yet.';
  } catch (e) {}
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/api/metrics"):
            with LOCK:
                body = json.dumps(STATE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Tracking Dashboard for CerebroSpheroid V6 TPU Runs")
    parser.add_argument("--vm", default="cerebro-v6-micro-v6e4")
    parser.add_argument("--zone", default="europe-west4-a")
    parser.add_argument("--log-path", default="~/work/cerebro_v6/logs/v6_micro_25b.log")
    parser.add_argument("--model", default="v6_micro")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()

    STATE.update({"vm": args.vm, "zone": args.zone, "log_path": args.log_path})
    t = threading.Thread(
        target=poll_loop, args=(args.vm, args.zone, args.log_path, args.model, args.interval), daemon=True
    )
    t.start()

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), Handler) as srv:
        print(f"Live TPU Tracker GUI running at http://127.0.0.1:{args.port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
