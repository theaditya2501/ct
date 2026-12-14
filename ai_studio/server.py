import asyncio
import csv
import io
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import bankroll, db, ml_engine

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AI_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="WinGo 1Min AI & ML Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RoundItem(BaseModel):
    issue_no: str
    number: int
    source: Optional[str] = "live"
    recorded_at: Optional[str] = None


class IngestRequest(BaseModel):
    rounds: List[RoundItem]
    auto_train: Optional[bool] = False


class ImportTextRequest(BaseModel):
    text: str
    source: Optional[str] = "import"


class PredictRequest(BaseModel):
    issue_no: Optional[str] = None


class SeedRequest(BaseModel):
    count: Optional[int] = 150


class BankrollStartRequest(BaseModel):
    initial_balance: float = 20.0
    target_balance: float = 30.0
    stop_loss: Optional[float] = None
    min_confidence: Optional[float] = None
    strategy: str = "auto"
    mode: str = "size"


class WSManager:
    def __init__(self) -> None:
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        dead = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = WSManager()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=25.0)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        ws_manager.disconnect(ws)


@app.on_event("startup")
async def on_startup() -> None:
    db.init_db()
    if os.environ.get("WINGO_AUTO_LOOP") == "1":
        asyncio.create_task(_background_auto_loop())


async def _background_auto_loop() -> None:
    """24/7 server-side loop: predicts every new round and retrains every 15 rounds."""
    last_issue = ""
    rounds_since_train = 0
    while True:
        try:
            db.reconcile_pending()
            all_asc = db.get_all_rounds_asc()
            if all_asc:
                cur_issue = all_asc[-1]["issue_no"]
                if cur_issue != last_issue:
                    last_issue = cur_issue
                    rounds_since_train += 1
                    if rounds_since_train >= 15 or not os.path.exists(ml_engine.BUNDLE_PATH):
                        res = ml_engine.train_local_models(all_asc)
                        if res.get("ok"):
                            db.save_model_run(
                                res["samples_count"], res["size_accuracy"],
                                res["color_accuracy"], res["top3_accuracy"], res["final_loss"]
                            )
                        rounds_since_train = 0

                    next_issue = str(int(cur_issue) + 1) if cur_issue.isdigit() else "next"
                    m_stats = db.get_rolling_model_stats(50)
                    local_pred = ml_engine.predict_next_round(all_asc, m_stats)
                    db.save_prediction({"issue_no": next_issue, **local_pred, "groq_reasoning": ""})

                    br_size = db.get_active_bankroll("size")
                    sess_s = br_size.get("session")
                    if sess_s and sess_s["status"] == "ACTIVE":
                        plan_s = bankroll.compute_bet_plan(
                            sess_s["current_balance"], sess_s["target_balance"], sess_s["stop_loss"],
                            sess_s["min_confidence"], sess_s["strategy"], local_pred, sess_s["consecutive_losses"]
                        )
                        db.record_planned_bet(sess_s["id"], next_issue, plan_s, local_pred["size_prob"])

                    br_num = db.get_active_bankroll("number")
                    sess_n = br_num.get("session")
                    if sess_n and sess_n["status"] == "ACTIVE":
                        plan_n = bankroll.compute_number_bet_plan(
                            sess_n["current_balance"], sess_n["target_balance"], sess_n["stop_loss"], local_pred
                        )
                        db.record_planned_bet(sess_n["id"], next_issue, plan_n, 0.0)

                    br_col = db.get_active_bankroll("color")
                    sess_c = br_col.get("session")
                    if sess_c and sess_c["status"] == "ACTIVE":
                        plan_c = bankroll.compute_color_bet_plan(
                            sess_c["current_balance"], sess_c["target_balance"], sess_c["stop_loss"], local_pred
                        )
                        db.record_planned_bet(sess_c["id"], next_issue, plan_c, max(local_pred["color_probs"].values()))
                    await ws_manager.broadcast({"type": "update", "issue_no": next_issue})
        except Exception:
            pass
        await asyncio.sleep(10)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/rounds")
def list_rounds(limit: int = 120) -> Dict[str, Any]:
    rounds_desc = db.get_rounds(limit=limit, ascending=False)
    all_asc = db.get_all_rounds_asc()
    stats = ml_engine.compute_chart_stats(all_asc)
    patterns = ml_engine.analyze_patterns(all_asc)
    hourly = ml_engine.compute_hourly_stats(all_asc)
    next_issue = ""
    if all_asc:
        last_issue = all_asc[-1]["issue_no"]
        if last_issue.isdigit():
            next_issue = str(int(last_issue) + 1)
    return {
        "rounds": rounds_desc,
        "stats": stats,
        "patterns": patterns,
        "hourly": hourly,
        "next_issue_guess": next_issue,
    }


@app.post("/api/rounds/sync-vps")
def sync_from_vps(vps_url: str = "http://178.83.59.112:8765/api/history?limit=2000") -> Dict[str, Any]:
    """Pull live recorded rounds from the 24/7 Kuro VPS viewer API."""
    try:
        resp = requests.get(vps_url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to reach VPS ({e})")

    rounds = data.get("rounds", [])
    res = db.upsert_rounds(rounds, default_source="kuro_vps")
    all_asc = db.get_all_rounds_asc()
    return {"sync": res, "total_local": len(all_asc), "total_vps": data.get("total", len(rounds))}


@app.post("/api/rounds/ingest")
def ingest_rounds(payload: IngestRequest) -> Dict[str, Any]:
    items = [r.model_dump() for r in payload.rounds]
    res = db.upsert_rounds(items, default_source="live")
    train_res = None
    if payload.auto_train and res["inserted"] > 0:
        all_asc = db.get_all_rounds_asc()
        if len(all_asc) >= ml_engine.MIN_TRAIN_ROUNDS:
            train_res = ml_engine.train_local_models(all_asc)
            if train_res.get("ok"):
                db.save_model_run(
                    train_res["samples_count"],
                    train_res["size_accuracy"],
                    train_res["color_accuracy"],
                    train_res["top3_accuracy"],
                    train_res["final_loss"],
                )
    return {"ingest": res, "auto_train": train_res}


@app.post("/api/rounds/import")
def import_rounds_text(payload: ImportTextRequest) -> Dict[str, Any]:
    """Parse lines of '<issue_no> <number>' or '<issue_no>,<number>' or JSON."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty import text")
    items: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r'^(\d{8,20})[\s,;|]+(\d)\b', line)
        if m:
            items.append({"issue_no": m.group(1), "number": int(m.group(2)), "source": payload.source})
    if not items:
        raise HTTPException(status_code=400, detail="No valid '<issue_no> <digit>' rows found")
    return db.upsert_rounds(items, default_source=payload.source or "import")


@app.post("/api/rounds/seed-demo")
def seed_demo(payload: SeedRequest) -> Dict[str, Any]:
    """Generate synthetic WinGo 1Min rounds for testing the ML pipeline."""
    count = max(30, min(500, payload.count or 150))
    rng = np.random.default_rng()
    today_prefix = datetime.now(timezone.utc).strftime("%Y%m%d")
    items = []
    for i in range(1, count + 1):
        issue_no = f"{today_prefix}{i:05d}"
        num = int(rng.integers(0, 10))
        items.append({"issue_no": issue_no, "number": num, "source": "demo_seed"})
    res = db.upsert_rounds(items, default_source="demo_seed")
    return {"seeded": res, "note": "Synthetic demo data for testing only."}


@app.post("/api/rounds/clear")
def clear_rounds() -> Dict[str, Any]:
    conn = db.get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM rounds")
    cur.execute("DELETE FROM predictions")
    cur.execute("DELETE FROM model_runs")
    conn.commit()
    conn.close()
    if os.path.exists(ml_engine.WEIGHTS_PATH):
        os.remove(ml_engine.WEIGHTS_PATH)
    return {"cleared": True}


@app.post("/api/model/train")
def train_model() -> Dict[str, Any]:
    all_asc = db.get_all_rounds_asc()
    res = ml_engine.train_local_models(all_asc)
    if res.get("ok"):
        db.save_model_run(
            res["samples_count"],
            res["size_accuracy"],
            res["color_accuracy"],
            res["top3_accuracy"],
            res["final_loss"],
        )
    return res


@app.get("/api/model/status")
def model_status() -> Dict[str, Any]:
    all_asc = db.get_all_rounds_asc()
    latest = db.get_latest_model_run()
    return {
        "total_rounds": len(all_asc),
        "min_train_rounds": ml_engine.MIN_TRAIN_ROUNDS,
        "weights_ready": os.path.exists(ml_engine.BUNDLE_PATH) or os.path.exists(ml_engine.WEIGHTS_PATH),
        "latest_run": latest,
    }


@app.get("/api/model/runs")
def model_runs(limit: int = 30) -> Dict[str, Any]:
    return {"runs": db.get_model_runs(limit=limit)}


@app.post("/api/predict")
def predict(payload: PredictRequest) -> Dict[str, Any]:
    all_asc = db.get_all_rounds_asc()
    stats = ml_engine.compute_chart_stats(all_asc)

    next_issue = (payload.issue_no or "").strip()
    if not next_issue:
        if all_asc and all_asc[-1]["issue_no"].isdigit():
            next_issue = str(int(all_asc[-1]["issue_no"]) + 1)
        else:
            next_issue = datetime.now(timezone.utc).strftime("%Y%m%d00001")

    m_stats = db.get_rolling_model_stats(50)
    local_pred = ml_engine.predict_next_round(all_asc, m_stats)

    pred_record = {
        "issue_no": next_issue,
        **local_pred,
        "groq_reasoning": "",
    }
    pred_id = db.save_prediction(pred_record)

    # If active bankroll sessions exist (size & number), generate & log plans
    br_state = db.get_active_bankroll("size")
    br_plan = None
    sess = br_state.get("session")
    if sess and sess["status"] == "ACTIVE":
        br_plan = bankroll.compute_bet_plan(
            current_balance=sess["current_balance"],
            target_balance=sess["target_balance"],
            stop_loss=sess["stop_loss"],
            min_confidence=sess["min_confidence"],
            strategy=sess["strategy"],
            prediction=local_pred,
            consecutive_losses=sess["consecutive_losses"],
        )
        db.record_planned_bet(sess["id"], next_issue, br_plan, local_pred["size_prob"])

    br_num_state = db.get_active_bankroll("number")
    br_num_plan = None
    sess_n = br_num_state.get("session")
    if sess_n and sess_n["status"] == "ACTIVE":
        br_num_plan = bankroll.compute_number_bet_plan(
            current_balance=sess_n["current_balance"],
            target_balance=sess_n["target_balance"],
            stop_loss=sess_n["stop_loss"],
            prediction=local_pred,
        )
        db.record_planned_bet(sess_n["id"], next_issue, br_num_plan, 0.0)

    br_col_state = db.get_active_bankroll("color")
    br_col_plan = None
    sess_c = br_col_state.get("session")
    if sess_c and sess_c["status"] == "ACTIVE":
        br_col_plan = bankroll.compute_color_bet_plan(
            current_balance=sess_c["current_balance"],
            target_balance=sess_c["target_balance"],
            stop_loss=sess_c["stop_loss"],
            prediction=local_pred,
        )
        db.record_planned_bet(sess_c["id"], next_issue, br_col_plan, max(local_pred["color_probs"].values()))

    return {
        "id": pred_id,
        "issue_no": next_issue,
        "prediction": local_pred,
        "stats": stats,
        "bankroll_plan": br_plan,
        "number_plan": br_num_plan,
        "color_plan": br_col_plan,
    }


@app.post("/api/bankroll/start")
def start_bankroll(payload: BankrollStartRequest) -> Dict[str, Any]:
    if payload.initial_balance < 1:
        raise HTTPException(status_code=400, detail="Initial balance must be at least 1")
    mode = payload.mode if payload.mode in ("size", "number", "color") else "size"
    stop_loss = max(0.0, payload.stop_loss) if payload.stop_loss is not None else 0.0
    min_conf = max(50.0, min(95.0, payload.min_confidence)) if payload.min_confidence is not None else 62.0

    sess = db.create_bankroll_session(
        initial_balance=payload.initial_balance,
        target_balance=max(payload.initial_balance + 1, payload.target_balance),
        stop_loss=stop_loss,
        min_confidence=min_conf,
        strategy=payload.strategy or "auto",
        mode=mode,
    )
    all_asc = db.get_all_rounds_asc()
    next_issue = str(int(all_asc[-1]["issue_no"]) + 1) if (all_asc and all_asc[-1]["issue_no"].isdigit()) else "next"
    m_stats = db.get_rolling_model_stats(50)
    local_pred = ml_engine.predict_next_round(all_asc, m_stats)
    if mode == "number":
        plan = bankroll.compute_number_bet_plan(
            current_balance=sess["current_balance"],
            target_balance=sess["target_balance"],
            stop_loss=sess["stop_loss"],
            prediction=local_pred,
        )
    elif mode == "color":
        plan = bankroll.compute_color_bet_plan(
            current_balance=sess["current_balance"],
            target_balance=sess["target_balance"],
            stop_loss=sess["stop_loss"],
            prediction=local_pred,
        )
    else:
        plan = bankroll.compute_bet_plan(
            current_balance=sess["current_balance"],
            target_balance=sess["target_balance"],
            stop_loss=sess["stop_loss"],
            min_confidence=sess["min_confidence"],
            strategy=sess["strategy"],
            prediction=local_pred,
            consecutive_losses=0,
        )
    db.record_planned_bet(sess["id"], next_issue, plan, local_pred["size_prob"])
    return {"session": sess, "plan": plan, "issue_no": next_issue}


@app.get("/api/bankroll/status")
def bankroll_status(mode: str = "size", session_id: Optional[int] = None) -> Dict[str, Any]:
    m = mode if mode in ("size", "number", "color") else "size"
    return db.get_active_bankroll(m, session_id=session_id)


@app.get("/api/bankroll/sessions")
def bankroll_sessions(mode: str = "size", limit: int = 30) -> Dict[str, Any]:
    m = mode if mode in ("size", "number", "color") else "size"
    return {"sessions": db.list_bankroll_sessions(m, limit=limit)}


@app.get("/api/bankroll/export")
def export_bankroll_csv(mode: str = "size") -> PlainTextResponse:
    m = mode if mode in ("size", "number", "color") else "size"
    br = db.get_active_bankroll(m)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["issue_no", "action", "pick", "stake", "confidence", "consensus", "actual_number", "actual_size", "pnl", "balance_after", "status", "reason", "created_at"])
    for b in br.get("bets", []):
        writer.writerow([
            b["issue_no"], b["action"], b["pick"], b["stake"], b["confidence"], b["consensus"],
            b["actual_number"], b["actual_size"], b["pnl"], b["balance_after"], b["status"], b["reason"], b["created_at"]
        ])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="wingo_{m}_bet_history.csv"'},
    )


@app.get("/api/predictions")
def list_predictions(limit: int = 100) -> Dict[str, Any]:
    db.reconcile_pending()
    res_display = db.get_predictions(limit=limit)
    res_all = db.get_predictions(limit=5000)
    all_asc = db.get_all_rounds_asc()
    res_display["hourly_accuracy"] = ml_engine.compute_hourly_accuracy(all_asc, res_all["items"])

    # Compute individual live accuracy for each of the 4 models across ALL graded predictions
    model_keys = ("xgboost_gpu", "lightgbm", "extra_trees", "mlp_neural_net")
    m_stats = {k: {"hits": 0, "total": 0, "acc": None} for k in model_keys}
    for p in res_all["items"]:
        actual_sz = p.get("actual_size")
        if not actual_sz:
            continue
        mb = p.get("model_breakdown") or {}
        for k in model_keys:
            m = mb.get(k)
            if isinstance(m, dict) and "size" in m:
                m_stats[k]["total"] += 1
                if m["size"] == actual_sz:
                    m_stats[k]["hits"] += 1
    for k, st in m_stats.items():
        if st["total"] > 0:
            st["acc"] = round((st["hits"] / st["total"]) * 100, 1)
    res_display["model_accuracy"] = m_stats
    return res_display


@app.get("/api/predictions/export")
def export_predictions_csv() -> PlainTextResponse:
    data = db.get_predictions(limit=5000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "issue_no", "predicted_size", "size_prob", "predicted_color",
        "top_numbers", "actual_number", "actual_size", "actual_color",
        "size_correct", "color_correct", "top3_correct", "created_at",
    ])
    for p in data["items"]:
        writer.writerow([
            p["id"], p["issue_no"], p["predicted_size"], p["size_prob"], p["predicted_color"],
            " ".join(map(str, p["top_numbers"])), p["actual_number"], p["actual_size"], p["actual_color"],
            p["size_correct"], p["color_correct"], p["top3_correct"], p["created_at"],
        ])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="wingo_predictions_history.csv"'},
    )


@app.get("/api/collector.js", response_class=PlainTextResponse)
def collector_script() -> str:
    """Browser console / snippet script that reads visible WinGo 1Min history rows and pushes to localhost:8765."""
    return r"""(function(){
  if(window.__wingoCollector){clearInterval(window.__wingoCollector);console.log('[WinGo AI] Restarting collector...');}
  const ENDPOINT = 'http://localhost:8765/api/rounds/ingest';
  let seen = new Set();
  function scrape(){
    const rows = [];
    // Match visible period rows in WinGo Game History table
    document.querySelectorAll('.GameRecord__C-body .van-row, .GameRecord__C-body > div').forEach(el => {
      const txt = (el.innerText || '').trim();
      const m = txt.match(/(\d{10,18})[\s\S]*?\b(\d)\b/);
      if(m){
        const issue = m[1], num = parseInt(m[2], 10);
        if(!seen.has(issue)){ rows.push({issue_no: issue, number: num, source: 'live_dom'}); seen.add(issue); }
      }
    });
    if(rows.length){
      fetch(ENDPOINT, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({rounds: rows, auto_train: true})})
        .then(r => r.json())
        .then(d => console.log('[WinGo AI] Synced', rows.length, 'rounds ->', d))
        .catch(e => console.warn('[WinGo AI] Server unreachable:', e));
    }
  }
  scrape();
  window.__wingoCollector = setInterval(scrape, 5000);
  console.log('[WinGo AI] Live DOM Collector active (polling every 5s).');
})();"""


@app.get("/ai")
@app.get("/ai/")
def ai_studio_page() -> FileResponse:
    return FileResponse(os.path.join(AI_DIR, "index.html"))


# Mount static directories from the mirrored site
if os.path.isdir(os.path.join(BASE_DIR, "static")):
    app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
if os.path.isdir(os.path.join(BASE_DIR, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(BASE_DIR, "assets")), name="assets")


@app.get("/")
def mirrored_root() -> FileResponse:
    if os.environ.get("WINGO_ROOT_MODE") == "studio":
        return FileResponse(os.path.join(AI_DIR, "index.html"))
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


if __name__ == "__main__":
    uvicorn.run("ai_studio.server:app", host="127.0.0.1", port=8765, reload=False)
