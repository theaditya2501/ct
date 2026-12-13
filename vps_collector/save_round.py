#!/usr/bin/env python3
"""Save WinGo 1Min rounds into SQLite (wingo_data.db) and CSV (wingo_rounds.csv)."""
import csv
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

BASE = "/opt/wingo-collector"
DB_PATH = os.path.join(BASE, "wingo_data.db")
CSV_PATH = os.path.join(BASE, "wingo_rounds.csv")


def derive(num: int):
    size = "big" if num >= 5 else "small"
    if num == 0:
        return size, "red", "violet"
    if num == 5:
        return size, "green", "violet"
    if num in (1, 3, 7, 9):
        return size, "green", ""
    return size, "red", ""


def main():
    raw = sys.stdin.read().strip()
    if not raw:
        return
    items = json.loads(raw)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rounds (
            issue_no TEXT PRIMARY KEY,
            number INTEGER NOT NULL,
            size TEXT NOT NULL,
            color TEXT NOT NULL,
            color_secondary TEXT DEFAULT '',
            source TEXT DEFAULT 'kuro_vps',
            recorded_at TEXT NOT NULL
        )
        """
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    inserted_rows = []
    for item in items:
        issue = str(item.get("issue_no", "")).strip()
        num = int(item["number"])
        if not issue or num < 0 or num > 9:
            continue
        cur.execute("SELECT 1 FROM rounds WHERE issue_no = ?", (issue,))
        if cur.fetchone() is None:
            size, color, sec = derive(num)
            cur.execute(
                "INSERT INTO rounds (issue_no, number, size, color, color_secondary, source, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (issue, num, size, color, sec, "kuro_vps", now_iso),
            )
            inserted_rows.append([issue, num, size, color, sec, "kuro_vps", now_iso])

    conn.commit()
    cur.execute("SELECT COUNT(*) FROM rounds")
    total = cur.fetchone()[0]
    conn.close()

    if inserted_rows:
        write_header = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["issue_no", "number", "size", "color", "color_secondary", "source", "recorded_at"])
            w.writerows(inserted_rows)

    print(json.dumps({"inserted": len(inserted_rows), "total": total}))


if __name__ == "__main__":
    main()
