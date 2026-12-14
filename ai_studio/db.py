import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DB_PATH = os.environ.get("WINGO_DB_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "wingo_data.db")


def derive_attributes(number: int) -> Dict[str, str]:
    """Derive WinGo size and color attributes from winning digit 0-9."""
    size = "big" if number >= 5 else "small"
    if number == 0:
        color = "red"
        color_secondary = "violet"
    elif number == 5:
        color = "green"
        color_secondary = "violet"
    elif number in (1, 3, 7, 9):
        color = "green"
        color_secondary = ""
    else:
        color = "red"
        color_secondary = ""
    return {
        "size": size,
        "color": color,
        "color_secondary": color_secondary,
    }


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rounds (
            issue_no TEXT PRIMARY KEY,
            number INTEGER NOT NULL,
            size TEXT NOT NULL,
            color TEXT NOT NULL,
            color_secondary TEXT DEFAULT '',
            source TEXT DEFAULT 'manual',
            recorded_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            issue_no TEXT NOT NULL,
            predicted_size TEXT NOT NULL,
            size_prob REAL NOT NULL,
            predicted_color TEXT NOT NULL,
            color_probs TEXT NOT NULL,
            top_numbers TEXT NOT NULL,
            number_probs TEXT NOT NULL,
            model_breakdown TEXT NOT NULL,
            groq_reasoning TEXT DEFAULT '',
            actual_number INTEGER,
            actual_size TEXT,
            actual_color TEXT,
            size_correct INTEGER,
            color_correct INTEGER,
            top3_correct INTEGER,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS model_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            samples_count INTEGER NOT NULL,
            size_accuracy REAL NOT NULL,
            color_accuracy REAL NOT NULL,
            top3_accuracy REAL NOT NULL,
            final_loss REAL NOT NULL,
            trained_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS bankroll_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mode TEXT DEFAULT 'size',
            initial_balance REAL NOT NULL,
            current_balance REAL NOT NULL,
            target_balance REAL NOT NULL,
            stop_loss REAL NOT NULL,
            min_confidence REAL NOT NULL,
            strategy TEXT NOT NULL,
            status TEXT DEFAULT 'ACTIVE',
            consecutive_losses INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    cols = [r[1] for r in cur.execute("PRAGMA table_info(bankroll_sessions)").fetchall()]
    if "mode" not in cols:
        cur.execute("ALTER TABLE bankroll_sessions ADD COLUMN mode TEXT DEFAULT 'size'")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS bankroll_bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            issue_no TEXT NOT NULL,
            action TEXT NOT NULL,
            pick TEXT NOT NULL,
            stake REAL NOT NULL,
            confidence REAL NOT NULL,
            consensus TEXT NOT NULL,
            reason TEXT NOT NULL,
            actual_size TEXT,
            actual_number INTEGER,
            pnl REAL,
            balance_after REAL,
            status TEXT DEFAULT 'PENDING',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def upsert_rounds(items: List[Dict[str, Any]], default_source: str = "live") -> Dict[str, int]:
    """Insert new WinGo 1Min rounds and grade any matching predictions."""
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    inserted = 0
    skipped = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for item in items:
        issue_no = str(item.get("issue_no", "")).strip()
        if not issue_no:
            skipped += 1
            continue
        try:
            number = int(item["number"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if number < 0 or number > 9:
            skipped += 1
            continue

        attrs = derive_attributes(number)
        source = str(item.get("source") or default_source)
        recorded_at = str(item.get("recorded_at") or now_iso)

        cur.execute("SELECT 1 FROM rounds WHERE issue_no = ?", (issue_no,))
        exists = cur.fetchone() is not None
        if not exists:
            cur.execute(
                """
                INSERT INTO rounds (issue_no, number, size, color, color_secondary, source, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    issue_no,
                    number,
                    attrs["size"],
                    attrs["color"],
                    attrs["color_secondary"],
                    source,
                    recorded_at,
                ),
            )
            inserted += 1
        else:
            skipped += 1

        # Grade any ungraded predictions for this issue_no
        cur.execute(
            "SELECT id, predicted_size, predicted_color, top_numbers FROM predictions WHERE issue_no = ? AND actual_number IS NULL",
            (issue_no,),
        )
        preds = cur.fetchall()
        for p in preds:
            top_nums = json.loads(p["top_numbers"])
            size_ok = 1 if p["predicted_size"] == attrs["size"] else 0
            color_ok = 1 if (p["predicted_color"] == attrs["color"] or p["predicted_color"] == attrs["color_secondary"]) else 0
            top3_ok = 1 if number in top_nums else 0
            cur.execute(
                """
                UPDATE predictions
                SET actual_number = ?, actual_size = ?, actual_color = ?,
                    size_correct = ?, color_correct = ?, top3_correct = ?
                WHERE id = ?
                """,
                (number, attrs["size"], attrs["color"], size_ok, color_ok, top3_ok, p["id"]),
            )

        # Auto-settle any pending bankroll bets for this issue_no
        cur.execute(
            "SELECT * FROM bankroll_bets WHERE issue_no = ? AND status = 'PENDING'",
            (issue_no,),
        )
        for bet in cur.fetchall():
            cur.execute("SELECT * FROM bankroll_sessions WHERE id = ?", (bet["session_id"],))
            sess = cur.fetchone()
            if not sess:
                continue
            if bet["action"] == "BET":
                won = (bet["pick"] == attrs["size"])
                pnl = round(bet["stake"] * 0.96, 2) if won else round(-bet["stake"], 2)
                new_bal = round(max(0.0, sess["current_balance"] + pnl), 2)
                new_consec = 0 if won else (sess["consecutive_losses"] + 1)
                bet_status = "WON" if won else "LOST"
            else:
                pnl = 0.0
                new_bal = sess["current_balance"]
                new_consec = sess["consecutive_losses"]
                bet_status = "SKIPPED"

            sess_status = "ACTIVE"
            if new_bal >= sess["target_balance"]:
                sess_status = "TARGET_REACHED"
            elif new_bal < 1.0:
                sess_status = "LOSS"

            cur.execute(
                """
                UPDATE bankroll_bets
                SET actual_size = ?, actual_number = ?, pnl = ?, balance_after = ?, status = ?
                WHERE id = ?
                """,
                (attrs["size"], number, pnl, new_bal, bet_status, bet["id"]),
            )
            cur.execute(
                """
                UPDATE bankroll_sessions
                SET current_balance = ?, consecutive_losses = ?, status = ?
                WHERE id = ?
                """,
                (new_bal, new_consec, sess_status, sess["id"]),
            )

    conn.commit()
    conn.close()
    return {"inserted": inserted, "skipped": skipped}


def get_rounds(limit: int = 200, ascending: bool = False) -> List[Dict[str, Any]]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    order = "ASC" if ascending else "DESC"
    cur.execute(f"SELECT * FROM rounds ORDER BY issue_no {order} LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_all_rounds_asc() -> List[Dict[str, Any]]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM rounds ORDER BY issue_no ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def save_prediction(pred: Dict[str, Any]) -> int:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()
    issue_no = str(pred["issue_no"])

    # Check if round already exists to grade immediately
    cur.execute("SELECT * FROM rounds WHERE issue_no = ?", (issue_no,))
    actual = cur.fetchone()
    actual_number = actual["number"] if actual else None
    actual_size = actual["size"] if actual else None
    actual_color = actual["color"] if actual else None
    actual_sec = actual["color_secondary"] if actual else ""
    size_ok = (1 if pred["predicted_size"] == actual_size else 0) if actual else None
    color_ok = (1 if (pred["predicted_color"] == actual_color or pred["predicted_color"] == actual_sec) else 0) if actual else None
    top3_ok = (1 if actual_number in pred["top_numbers"] else 0) if actual else None

    cur.execute("SELECT id FROM predictions WHERE issue_no = ?", (issue_no,))
    existing = cur.fetchone()
    if existing:
        cur.execute(
            """
            UPDATE predictions
            SET predicted_size = ?, size_prob = ?, predicted_color = ?, color_probs = ?,
                top_numbers = ?, number_probs = ?, model_breakdown = ?, groq_reasoning = ?,
                actual_number = ?, actual_size = ?, actual_color = ?,
                size_correct = ?, color_correct = ?, top3_correct = ?, created_at = ?
            WHERE id = ?
            """,
            (
                pred["predicted_size"],
                float(pred["size_prob"]),
                pred["predicted_color"],
                json.dumps(pred["color_probs"]),
                json.dumps(pred["top_numbers"]),
                json.dumps(pred["number_probs"]),
                json.dumps(pred["model_breakdown"]),
                pred.get("groq_reasoning", ""),
                actual_number,
                actual_size,
                actual_color,
                size_ok,
                color_ok,
                top3_ok,
                now_iso,
                existing["id"],
            ),
        )
        pred_id = existing["id"]
    else:
        cur.execute(
            """
            INSERT INTO predictions (
                issue_no, predicted_size, size_prob, predicted_color, color_probs,
                top_numbers, number_probs, model_breakdown, groq_reasoning,
                actual_number, actual_size, actual_color, size_correct, color_correct, top3_correct, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                issue_no,
                pred["predicted_size"],
                float(pred["size_prob"]),
                pred["predicted_color"],
                json.dumps(pred["color_probs"]),
                json.dumps(pred["top_numbers"]),
                json.dumps(pred["number_probs"]),
                json.dumps(pred["model_breakdown"]),
                pred.get("groq_reasoning", ""),
                actual_number,
                actual_size,
                actual_color,
                size_ok,
                color_ok,
                top3_ok,
                now_iso,
            ),
        )
        pred_id = cur.lastrowid
    conn.commit()
    conn.close()
    return pred_id


def get_predictions(limit: int = 50) -> Dict[str, Any]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = []
    for r in cur.fetchall():
        d = dict(r)
        d["color_probs"] = json.loads(d["color_probs"])
        d["top_numbers"] = json.loads(d["top_numbers"])
        d["number_probs"] = json.loads(d["number_probs"])
        d["model_breakdown"] = json.loads(d["model_breakdown"])
        rows.append(d)

    cur.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN actual_number IS NOT NULL THEN 1 ELSE 0 END) AS graded,
            SUM(COALESCE(size_correct, 0)) AS size_hits,
            SUM(COALESCE(color_correct, 0)) AS color_hits,
            SUM(COALESCE(top3_correct, 0)) AS top3_hits
        FROM predictions
        """
    )
    stats = dict(cur.fetchone())
    conn.close()
    return {"items": rows, "stats": stats}


def save_model_run(samples_count: int, size_acc: float, color_acc: float, top3_acc: float, loss: float) -> None:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO model_runs (samples_count, size_accuracy, color_accuracy, top3_accuracy, final_loss, trained_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (samples_count, size_acc, color_acc, top3_acc, loss, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def get_latest_model_run() -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_model_runs(limit: int = 30) -> List[Dict[str, Any]]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_rolling_model_stats(window: int = 50) -> Dict[str, Dict[str, Any]]:
    """Compute rolling live accuracy for each of the 4 models over the last `window` graded rounds."""
    keys = ("xgboost_gpu", "lightgbm", "extra_trees", "mlp_neural_net")
    stats = {k: {"hits": 0, "total": 0, "acc": None} for k in keys}
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT actual_size, model_breakdown FROM predictions WHERE actual_size IS NOT NULL ORDER BY id DESC LIMIT ?",
        (window,),
    )
    for row in cur.fetchall():
        actual_sz = row["actual_size"]
        try:
            mb = json.loads(row["model_breakdown"])
        except Exception:
            continue
        for k in keys:
            m = mb.get(k)
            if isinstance(m, dict) and "size" in m:
                stats[k]["total"] += 1
                if m["size"] == actual_sz:
                    stats[k]["hits"] += 1
    conn.close()
    for k, st in stats.items():
        if st["total"] > 0:
            st["acc"] = round((st["hits"] / st["total"]) * 100.0, 1)
    return stats


def create_bankroll_session(
    initial_balance: float,
    target_balance: float,
    stop_loss: float,
    min_confidence: float,
    strategy: str,
    mode: str = "size",
) -> Dict[str, Any]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()
    cur.execute(
        """
        INSERT INTO bankroll_sessions (
            mode, initial_balance, current_balance, target_balance, stop_loss,
            min_confidence, strategy, status, consecutive_losses, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', 0, ?)
        """,
        (mode, initial_balance, initial_balance, target_balance, stop_loss, min_confidence, strategy, now_iso),
    )
    sid = cur.lastrowid
    conn.commit()
    cur.execute("SELECT * FROM bankroll_sessions WHERE id = ?", (sid,))
    row = dict(cur.fetchone())
    conn.close()
    return row


def reconcile_pending() -> Dict[str, int]:
    """Grade any ungraded predictions and settle any PENDING bankroll_bets against `rounds`."""
    init_db()
    conn = get_conn()
    cur = conn.cursor()

    # 1. Grade ungraded predictions
    cur.execute(
        """
        SELECT p.id, p.predicted_size, p.predicted_color, p.top_numbers,
               r.number, r.size, r.color, r.color_secondary
        FROM predictions p
        JOIN rounds r ON p.issue_no = r.issue_no
        WHERE p.actual_number IS NULL
        """
    )
    graded_preds = 0
    for p in cur.fetchall():
        top_nums = json.loads(p["top_numbers"])
        size_ok = 1 if p["predicted_size"] == p["size"] else 0
        color_ok = 1 if (p["predicted_color"] == p["color"] or p["predicted_color"] == p["color_secondary"]) else 0
        top3_ok = 1 if p["number"] in top_nums else 0
        cur.execute(
            """
            UPDATE predictions
            SET actual_number = ?, actual_size = ?, actual_color = ?,
                size_correct = ?, color_correct = ?, top3_correct = ?
            WHERE id = ?
            """,
            (p["number"], p["size"], p["color"], size_ok, color_ok, top3_ok, p["id"]),
        )
        graded_preds += 1

    # 2. Settle PENDING bankroll bets in chronological order
    cur.execute(
        """
        SELECT b.*, r.number AS r_num, r.size AS r_size, r.color AS r_color, r.color_secondary AS r_sec
        FROM bankroll_bets b
        JOIN rounds r ON b.issue_no = r.issue_no
        WHERE b.status = 'PENDING'
        ORDER BY b.id ASC
        """
    )
    settled_bets = 0
    for bet in cur.fetchall():
        cur.execute("SELECT * FROM bankroll_sessions WHERE id = ?", (bet["session_id"],))
        sess = cur.fetchone()
        if not sess:
            continue
        if bet["action"] == "BET":
            sess_mode = sess["mode"] if "mode" in sess.keys() and sess["mode"] else "size"
            if sess_mode == "number":
                picks = [p.strip() for p in str(bet["pick"]).split(",") if p.strip().isdigit()]
                k = max(1, len(picks))
                stake_per_num = bet["stake"] / k
                won = str(bet["r_num"]) in picks
                pnl = round(stake_per_num * 8.82 - bet["stake"], 2) if won else round(-bet["stake"], 2)
            elif sess_mode == "color":
                pk = str(bet["pick"]).lower()
                if pk == "violet":
                    won = (bet["r_sec"] == "violet")
                    pnl = round(bet["stake"] * 3.41, 2) if won else round(-bet["stake"], 2)
                else:
                    won = (pk == bet["r_color"])
                    if won and bet["r_sec"] == "violet":
                        pnl = round(bet["stake"] * 0.47, 2)  # WinGo half-win on 0/5
                    elif won:
                        pnl = round(bet["stake"] * 0.96, 2)
                    else:
                        pnl = round(-bet["stake"], 2)
            else:
                won = (bet["pick"] == bet["r_size"])
                pnl = round(bet["stake"] * 0.96, 2) if won else round(-bet["stake"], 2)
            new_bal = round(max(0.0, sess["current_balance"] + pnl), 2)
            new_consec = 0 if won else (sess["consecutive_losses"] + 1)
            bet_status = "WON" if won else "LOST"
        else:
            pnl = 0.0
            new_bal = sess["current_balance"]
            new_consec = sess["consecutive_losses"]
            bet_status = "SKIPPED"

        sess_status = "ACTIVE"
        if new_bal >= sess["target_balance"]:
            sess_status = "TARGET_REACHED"
        elif new_bal < 1.0:
            sess_status = "LOSS"

        cur.execute(
            """
            UPDATE bankroll_bets
            SET actual_size = ?, actual_number = ?, pnl = ?, balance_after = ?, status = ?
            WHERE id = ?
            """,
            (bet["r_size"], bet["r_num"], pnl, new_bal, bet_status, bet["id"]),
        )
        cur.execute(
            """
            UPDATE bankroll_sessions
            SET current_balance = ?, consecutive_losses = ?, status = ?
            WHERE id = ?
            """,
            (new_bal, new_consec, sess_status, sess["id"]),
        )
        settled_bets += 1

    conn.commit()
    conn.close()
    return {"graded_preds": graded_preds, "settled_bets": settled_bets}


def get_active_bankroll(mode: str = "size", session_id: Optional[int] = None) -> Dict[str, Any]:
    reconcile_pending()
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    if session_id is not None:
        cur.execute("SELECT * FROM bankroll_sessions WHERE id = ?", (session_id,))
    else:
        cur.execute("SELECT * FROM bankroll_sessions WHERE COALESCE(mode, 'size') = ? ORDER BY id DESC LIMIT 1", (mode,))
    sess = cur.fetchone()
    if not sess:
        conn.close()
        return {"session": None, "bets": []}
    sess_d = dict(sess)
    cur.execute("SELECT * FROM bankroll_bets WHERE session_id = ? ORDER BY id DESC", (sess_d["id"],))
    bets = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"session": sess_d, "bets": bets}


def list_bankroll_sessions(mode: str = "size", limit: int = 30) -> List[Dict[str, Any]]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT s.*,
               COUNT(b.id) AS total_rows,
               SUM(CASE WHEN b.status = 'WON' THEN 1 ELSE 0 END) AS wins,
               SUM(CASE WHEN b.status = 'LOST' THEN 1 ELSE 0 END) AS losses,
               SUM(CASE WHEN b.status = 'SKIPPED' THEN 1 ELSE 0 END) AS skips
        FROM bankroll_sessions s
        LEFT JOIN bankroll_bets b ON b.session_id = s.id
        WHERE COALESCE(s.mode, 'size') = ?
        GROUP BY s.id
        ORDER BY s.id DESC
        LIMIT ?
        """,
        (mode, limit),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def record_planned_bet(session_id: int, issue_no: str, plan: Dict[str, Any], confidence: float) -> Dict[str, Any]:
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("SELECT id FROM bankroll_bets WHERE session_id = ? AND issue_no = ?", (session_id, issue_no))
    existing = cur.fetchone()
    if existing:
        cur.execute(
            """
            UPDATE bankroll_bets
            SET action = ?, pick = ?, stake = ?, confidence = ?, consensus = ?, reason = ?, created_at = ?
            WHERE id = ? AND status = 'PENDING'
            """,
            (plan["action"], plan["pick"], plan["stake"], confidence, plan["consensus"], plan["reason"], now_iso, existing["id"]),
        )
        bid = existing["id"]
    else:
        cur.execute(
            """
            INSERT INTO bankroll_bets (
                session_id, issue_no, action, pick, stake, confidence, consensus, reason, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (session_id, issue_no, plan["action"], plan["pick"], plan["stake"], confidence, plan["consensus"], plan["reason"], now_iso),
        )
        bid = cur.lastrowid
    conn.commit()
    cur.execute("SELECT * FROM bankroll_bets WHERE id = ?", (bid,))
    row = dict(cur.fetchone())
    conn.close()
    return row
