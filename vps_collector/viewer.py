#!/usr/bin/env python3
"""Lightweight WinGo 1Min history index viewer on port 8765 (stdlib only)."""
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BASE = "/opt/wingo-collector"
DB_PATH = os.path.join(BASE, "wingo_data.db")
CSV_PATH = os.path.join(BASE, "wingo_rounds.csv")

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>WinGo 1Min • Live Recorded History</title>
  <style>
    :root {
      --bg: #042218;
      --card: #0b4d36;
      --gold: #f5c837;
      --text: #f3f7f5;
      --muted: #a6c7b9;
      --green: #19a967;
      --red: #e64a4a;
      --violet: #9b4dca;
      --big: #f59e0b;
      --small: #60a5fa;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #0a4e37 0%, var(--bg) 75%);
      color: var(--text);
      min-height: 100vh;
      padding: 18px;
    }
    .wrap { max-width: 980px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; background: var(--card); border: 1px solid rgba(245,200,55,0.25);
      border-radius: 14px; padding: 14px 18px; margin-bottom: 16px;
    }
    h1 { font-size: 1.2rem; color: var(--gold); }
    .sub { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
    .actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .pill {
      padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
      background: rgba(245,200,55,0.14); color: var(--gold); border: 1px solid rgba(245,200,55,0.3);
    }
    .btn {
      text-decoration: none; cursor: pointer; border: none; border-radius: 8px;
      padding: 7px 12px; font-size: 0.8rem; font-weight: 700;
      background: linear-gradient(135deg, #fce34d, #d49a00); color: #241900;
    }
    .btn-dark { background: #13855c; color: #fff; }
    .card {
      background: var(--card); border: 1px solid rgba(245,200,55,0.22);
      border-radius: 14px; padding: 16px;
    }
    .toolbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 12px;
    }
    input {
      padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.2);
      background: #042a1e; color: #fff; font-size: 0.85rem; width: 240px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { padding: 10px 8px; border-bottom: 1px solid rgba(255,255,255,0.08); text-align: left; }
    th { color: var(--gold); font-weight: 700; position: sticky; top: 0; background: var(--card); }
    .ball {
      display: inline-flex; align-items: center; justify-content: center;
      width: 30px; height: 30px; border-radius: 50%; font-weight: 800; color: #fff;
    }
    .ball-green { background: var(--green); }
    .ball-red { background: var(--red); }
    .ball-0 { background: linear-gradient(135deg, var(--red) 50%, var(--violet) 50%); }
    .ball-5 { background: linear-gradient(135deg, var(--green) 50%, var(--violet) 50%); }
    .tag {
      display: inline-block; padding: 3px 9px; border-radius: 999px;
      font-size: 0.72rem; font-weight: 700; text-transform: uppercase; margin-left: 6px;
    }
    .tag-big { background: rgba(245,158,11,0.25); color: #fbbf24; }
    .tag-small { background: rgba(96,165,250,0.25); color: #93c5fd; }
    .tag-green { background: rgba(25,169,103,0.25); color: #6ee7b7; }
    .tag-red { background: rgba(230,74,74,0.25); color: #fca5a5; }
    .tag-violet { background: rgba(155,77,202,0.28); color: #e9d5ff; }
    .scroll { max-height: 72vh; overflow-y: auto; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>WinGo 1Min • Recorded History</h1>
      <div class="sub">24/7 Collector on 178.83.59.112 • Auto-refreshes every 15s</div>
    </div>
    <div class="actions">
      <span class="pill" id="totalPill">Loading...</span>
      <a class="btn btn-dark" href="/csv">Download CSV</a>
      <a class="btn" href="/db">Download SQLite DB</a>
    </div>
  </header>

  <div class="card">
    <div class="toolbar">
      <input type="text" id="searchBox" placeholder="Filter by Record No or Digit..." oninput="renderRows()" />
      <div class="sub" id="lastUpdated">Last updated: --</div>
    </div>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Record Number</th>
            <th>Time (IST)</th>
            <th>Result</th>
          </tr>
        </thead>
        <tbody id="rowsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let allRows = [];
const ballClass = (n) => n === 0 ? 'ball-0' : (n === 5 ? 'ball-5' : ([1,3,7,9].includes(n) ? 'ball-green' : 'ball-red'));

function fmtTime(iso) {
  try {
    return new Date(iso).toLocaleString('en-IN', {
      timeZone: 'Asia/Kolkata',
      year: 'numeric', month: 'short', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
    });
  } catch { return iso; }
}

function renderRows() {
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const filtered = q
    ? allRows.filter(r => r.issue_no.includes(q) || String(r.number) === q || r.size.includes(q) || r.color.includes(q))
    : allRows;

  document.getElementById('rowsBody').innerHTML = filtered.map((r, idx) => `
    <tr>
      <td style="color:var(--muted);">${idx + 1}</td>
      <td style="font-weight:700;font-variant-numeric:tabular-nums;">${r.issue_no}</td>
      <td style="color:var(--muted);">${fmtTime(r.recorded_at)}</td>
      <td>
        <span class="ball ${ballClass(r.number)}">${r.number}</span>
        <span class="tag tag-${r.size}">${r.size}</span>
        <span class="tag tag-${r.color}">${r.color}</span>
        ${r.color_secondary ? `<span class="tag tag-${r.color_secondary}">${r.color_secondary}</span>` : ''}
      </td>
    </tr>
  `).join('');
}

async function loadHistory() {
  try {
    const res = await fetch('/api/history?limit=500').then(r => r.json());
    allRows = res.rounds || [];
    document.getElementById('totalPill').textContent = `${res.total || 0} Rounds Saved`;
    document.getElementById('lastUpdated').textContent = `Last updated: ${new Date().toLocaleTimeString()}`;
    renderRows();
  } catch (e) {
    document.getElementById('lastUpdated').textContent = 'Error loading history';
  }
}

loadHistory();
setInterval(loadHistory, 15000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/history":
            qs = parse_qs(parsed.query)
            limit = min(2000, max(1, int(qs.get("limit", ["500"])[0])))
            rows = []
            total = 0
            if os.path.exists(DB_PATH):
                conn = sqlite3.connect(DB_PATH)
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM rounds")
                total = cur.fetchone()[0]
                cur.execute("SELECT * FROM rounds ORDER BY issue_no DESC LIMIT ?", (limit,))
                rows = [dict(r) for r in cur.fetchall()]
                conn.close()
            body = json.dumps({"total": total, "rounds": rows}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/csv" and os.path.exists(CSV_PATH):
            with open(CSV_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="wingo_rounds.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/db" and os.path.exists(DB_PATH):
            with open(DB_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", 'attachment; filename="wingo_data.db"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8765), Handler)
    server.serve_forever()
