"""Supplier Risk Score (CDC §6.1) : explicable, pondéré, lissé selon le volume d'observations.

Les pondérations sont des hypothèses de POC et ne représentent PAS une probabilité statistique.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Settings, confidence_level, risk_level
from src.data.processor import as_of_of

FACTOR_LABELS = {
    "history": "Historique des retards",
    "frequency": "Fréquence des retards",
    "open": "Situation des commandes ouvertes",
    "confirm": "Confirmations manquantes",
}


def _factors(df: pd.DataFrame, s: Settings) -> tuple[dict[str, float], dict[str, float]]:
    """Facteurs 0–100 + indicateurs bruts."""
    as_of = as_of_of(df)
    ev = df[df["evaluable"]]
    n = len(ev)
    late = ev[ev["is_late"]]
    late_rate = float(len(late) / n) if n else 0.0
    avg_delay = float(late["delay_days"].mean()) if len(late) else 0.0
    # Historique : 70 % taux de retard (50 % de retards = facteur maximal) + 30 % gravité (10 j = maximal)
    severity = min(avg_delay / 10.0, 1.0)
    history = 100 * (0.7 * min(late_rate / 0.5, 1.0) + 0.3 * severity)

    # Fréquence : retards par mois sur 180 jours (2 retards/mois ou plus = facteur maximal)
    window = late[late["promised_date"] > as_of - pd.Timedelta(days=180)]
    late_per_month = len(window) / 6.0
    frequency = min(late_per_month / 2.0, 1.0) * 100

    op = df[df["is_open"]]
    n_open = len(op)
    if n_open:
        pressure = op["open_overdue"].sum() + 0.5 * op["blocked"].sum() + 0.25 * op["due_soon"].sum()
        open_f = 100 * min(1.0, float(pressure) / n_open)
        unconf = op["missing_confirmation"].sum() / n_open * 100
    else:
        open_f, unconf = 0.0, 0.0

    factors = {"history": history, "frequency": frequency, "open": open_f, "confirm": unconf}
    raw = {"n_obs": n, "late_rate": late_rate * 100, "avg_delay": avg_delay, "late_6m": len(window),
           "open_lines": n_open, "open_overdue": int(op["open_overdue"].sum()) if n_open else 0,
           "unconfirmed": int(op["missing_confirmation"].sum()) if n_open else 0}
    return factors, raw


def score_group(df: pd.DataFrame, s: Settings, prior: float | None) -> dict:
    factors, raw = _factors(df, s)
    w = s.supplier_weights()
    contrib = {k: factors[k] * w[k] for k in factors}
    raw_score = float(sum(contrib.values()))
    n = raw["n_obs"]
    shrink = n / (n + s.shrinkage_k) if prior is not None else 1.0
    risk = raw_score * shrink + (prior if prior is not None else 0.0) * (1 - shrink)
    return {"raw_score": raw_score, "risk_score": float(risk), "factors": factors, "contrib": contrib,
            "shrink": shrink, **raw}


def score_suppliers(df: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Classement des fournisseurs : un fournisseur à une seule commande ne peut pas paraître aussi fiable
    qu'un fournisseur à historique conséquent (lissage vers la moyenne du portefeuille)."""
    s = settings or Settings()
    base = df[~df["is_cancelled"]]
    if base.empty:
        return pd.DataFrame(columns=["supplier_name", "risk_score", "raw_score", "level", "confidence", "n_obs"])
    groups = {name: g for name, g in base.groupby("supplier_name", sort=True)}
    raws = {name: score_group(g, s, prior=None) for name, g in groups.items()}
    pool = [r["raw_score"] for r in raws.values() if r["n_obs"] >= s.min_obs] or [r["raw_score"] for r in raws.values()]
    prior = float(np.mean(pool))

    rows = []
    for name, g in groups.items():
        sc = score_group(g, s, prior=prior)
        contrib_sorted = sorted(sc["contrib"].items(), key=lambda kv: kv[1], reverse=True)
        drivers = "; ".join(f"{FACTOR_LABELS[k]} (+{v:.0f} pts)" for k, v in contrib_sorted[:2] if v >= 1) or "Aucun facteur marquant"
        n_obs = sc["n_obs"]
        note = ""
        if n_obs < s.min_obs:
            note = f"Historique faible (n={n_obs}) : score ramené vers la moyenne du portefeuille ({prior:.0f})."
        rows.append({
            "supplier_name": name,
            "risk_score": round(sc["risk_score"], 1),
            "raw_score": round(sc["raw_score"], 1),
            "level": risk_level(sc["risk_score"]),
            "confidence": confidence_level(n_obs),
            "n_obs": n_obs,
            "n_orders": int(g["order_key"].nunique()),
            "late_rate": round(sc["late_rate"], 1),
            "avg_delay": round(sc["avg_delay"], 1),
            "late_6m": sc["late_6m"],
            "open_lines": sc["open_lines"],
            "open_overdue": sc["open_overdue"],
            "unconfirmed": sc["unconfirmed"],
            "f_history": round(sc["factors"]["history"], 1),
            "f_frequency": round(sc["factors"]["frequency"], 1),
            "f_open": round(sc["factors"]["open"], 1),
            "f_confirm": round(sc["factors"]["confirm"], 1),
            "drivers": drivers,
            "note": note,
        })
    out = pd.DataFrame(rows).sort_values(["risk_score", "n_obs"], ascending=[False, False]).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out
