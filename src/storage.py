"""Persistance SQLite légère : historique des analyses, dashboards, actions/recommandations, KPI validés.

Aucune donnée de commande n'est écrite ici (uniquement plans, configurations et décisions), et chaque enregistrement
est isolé par ``session_id`` : un utilisateur ne voit jamais les éléments d'un autre.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

ACTION_STATUSES = ["À examiner", "Validée", "En cours", "Résolue", "Rejetée"]
CLOSED = {"Résolue", "Rejetée"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts TEXT, question TEXT, intent TEXT, plan_json TEXT,
  summary TEXT, dataset_hash TEXT, rules_version TEXT);
CREATE TABLE IF NOT EXISTS dashboards (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, name TEXT, ts TEXT, config_json TEXT,
  UNIQUE(session_id, name));
CREATE TABLE IF NOT EXISTS actions (
  id TEXT, session_id TEXT, rec_json TEXT, title TEXT, entity TEXT, priority TEXT, status TEXT, owner TEXT,
  comment TEXT, rejection_reason TEXT, created_at TEXT, closed_at TEXT, PRIMARY KEY (id, session_id));
CREATE TABLE IF NOT EXISTS action_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, action_id TEXT, ts TEXT, field TEXT, old TEXT, new TEXT);
CREATE TABLE IF NOT EXISTS custom_kpis (
  id TEXT, session_id TEXT, proposal_json TEXT, status TEXT, ts TEXT, PRIMARY KEY (id, session_id));
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | None = None, session_id: str = "default") -> None:
        self.path = path or os.environ.get("SCI_DB_PATH", ".store/app.sqlite")
        self.session_id = session_id
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        if self._mem is not None:
            return self._mem
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _q(self, sql: str, args: tuple = ()) -> list[dict]:
        conn = self._conn()
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sql, args)
        rows = [dict(r) for r in cur.fetchall()]
        if self._mem is None:
            conn.close()
        return rows

    def _x(self, sql: str, args: tuple = ()) -> None:
        conn = self._conn()
        with conn:
            conn.execute(sql, args)
        if self._mem is None:
            conn.close()

    # ---------------------------------------------------------------- analyses
    def log_analysis(self, question: str, intent: str, plan_json: str, summary: str, dataset_hash: str,
                     rules_version: str) -> None:
        self._x("INSERT INTO analyses(session_id, ts, question, intent, plan_json, summary, dataset_hash, rules_version)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (self.session_id, _now(), question, intent, plan_json, summary[:2000], dataset_hash, rules_version))

    def list_analyses(self, limit: int = 50) -> list[dict]:
        return self._q("SELECT * FROM analyses WHERE session_id=? ORDER BY id DESC LIMIT ?", (self.session_id, limit))

    # ---------------------------------------------------------------- dashboards
    def save_dashboard(self, name: str, config_json: str) -> None:
        name = name.strip()
        if not name:
            raise ValueError("Le nom du dashboard est obligatoire.")
        self._x("INSERT INTO dashboards(session_id, name, ts, config_json) VALUES (?,?,?,?) "
                "ON CONFLICT(session_id, name) DO UPDATE SET config_json=excluded.config_json, ts=excluded.ts",
                (self.session_id, name, _now(), config_json))

    def list_dashboards(self) -> list[dict]:
        return self._q("SELECT name, ts, config_json FROM dashboards WHERE session_id=? ORDER BY ts DESC", (self.session_id,))

    def delete_dashboard(self, name: str) -> None:
        self._x("DELETE FROM dashboards WHERE session_id=? AND name=?", (self.session_id, name))

    # ---------------------------------------------------------------- actions
    def add_action(self, rec_id: str, rec_json: str, title: str, entity: str, priority: str) -> bool:
        if self._q("SELECT 1 FROM actions WHERE id=? AND session_id=?", (rec_id, self.session_id)):
            return False
        self._x("INSERT INTO actions(id, session_id, rec_json, title, entity, priority, status, owner, comment, "
                "rejection_reason, created_at, closed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (rec_id, self.session_id, rec_json, title, entity, priority, "À examiner", "", "", "", _now(), None))
        self._log(rec_id, "création", "", "À examiner")
        return True

    def _log(self, action_id: str, field: str, old: str, new: str) -> None:
        self._x("INSERT INTO action_history(session_id, action_id, ts, field, old, new) VALUES (?,?,?,?,?,?)",
                (self.session_id, action_id, _now(), field, old, new))

    def update_action(self, action_id: str, status: str | None = None, owner: str | None = None,
                      comment: str | None = None, rejection_reason: str | None = None) -> None:
        rows = self._q("SELECT * FROM actions WHERE id=? AND session_id=?", (action_id, self.session_id))
        if not rows:
            raise KeyError(f"Action inconnue : {action_id}")
        cur = rows[0]
        if status is not None:
            if status not in ACTION_STATUSES:
                raise ValueError(f"Statut invalide : {status}")
            if status == "Rejetée" and not (rejection_reason or cur["rejection_reason"]):
                raise ValueError("Un motif est obligatoire pour rejeter une recommandation.")
        updates: dict[str, str | None] = {}
        for f, v in (("status", status), ("owner", owner), ("comment", comment), ("rejection_reason", rejection_reason)):
            if v is not None and v != cur[f]:
                updates[f] = v
                self._log(action_id, f, str(cur[f] or ""), str(v))
        if "status" in updates:
            updates["closed_at"] = _now() if updates["status"] in CLOSED else None
        if updates:
            sets = ", ".join(f"{k}=?" for k in updates)
            self._x(f"UPDATE actions SET {sets} WHERE id=? AND session_id=?", (*updates.values(), action_id, self.session_id))

    def list_actions(self) -> list[dict]:
        return self._q("SELECT * FROM actions WHERE session_id=? ORDER BY created_at DESC", (self.session_id,))

    def action_history(self, action_id: str) -> list[dict]:
        return self._q("SELECT ts, field, old, new FROM action_history WHERE session_id=? AND action_id=? ORDER BY id",
                       (self.session_id, action_id))

    def followed_rate(self) -> tuple[float | None, int]:
        """Taux de recommandations suivies = (validées + en cours + résolues) / (toutes sauf à examiner)."""
        acts = self.list_actions()
        decided = [a for a in acts if a["status"] != "À examiner"]
        if not decided:
            return None, 0
        followed = [a for a in decided if a["status"] in ("Validée", "En cours", "Résolue")]
        return len(followed) / len(decided) * 100, len(decided)

    # ---------------------------------------------------------------- KPI validés
    def save_custom_kpi(self, kpi_id: str, proposal_json: str, status: str) -> None:
        self._x("INSERT INTO custom_kpis(id, session_id, proposal_json, status, ts) VALUES (?,?,?,?,?) "
                "ON CONFLICT(id, session_id) DO UPDATE SET status=excluded.status, proposal_json=excluded.proposal_json, "
                "ts=excluded.ts", (kpi_id, self.session_id, proposal_json, status, _now()))

    def list_custom_kpis(self, status: str | None = None) -> list[dict]:
        if status:
            return self._q("SELECT * FROM custom_kpis WHERE session_id=? AND status=?", (self.session_id, status))
        return self._q("SELECT * FROM custom_kpis WHERE session_id=?", (self.session_id,))


def dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


_ = closing
