"""Sélection des KPI autorisés, vérification des champs disponibles, conseil sur les KPI à suivre."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.kpi_engine import CATALOG, missing_fields

TOPICS: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("fiabilité des approvisionnements", ("fiabilit", "fiable", "ponctual", "livraison"),
     ["otd", "late_rate", "avg_delay", "complete_rate", "reliability_index", "performance_trend"]),
    ("risques", ("risque", "anticip", "alerte"),
     ["supplier_risk_score", "order_risk_score", "high_risk_orders", "at_risk_value", "recurrent_delay_suppliers",
      "performance_trend"]),
    ("charge opérationnelle", ("relance", "charge", "efficacit", "productiv", "confirmation"),
     ["intervention_rate", "unconfirmed_orders", "avg_confirmation_days", "avg_reminders", "blocked_rate"]),
    ("délais", ("delai", "lead", "duree"), ["avg_lead_time", "avg_delay", "otd", "due_soon_orders"]),
    ("pilotage global", ("pilot", "kpi", "indicateur", "suivre", "ajouter"),
     ["otd", "late_rate", "overdue_orders", "supplier_risk_score", "intervention_rate", "unconfirmed_orders",
      "overdue_value", "performance_trend"]),
]


@dataclass
class KPIAdvice:
    topic: str
    available: list[str]
    unavailable: list[tuple[str, list[str]]]  # (kpi_id, champs manquants)


def check_kpis(df: pd.DataFrame, kpi_ids: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Sépare les KPI calculables de ceux dont des champs manquent."""
    ok: list[str] = []
    ko: list[tuple[str, list[str]]] = []
    for k in kpi_ids:
        if k not in CATALOG:
            continue
        miss = missing_fields(df, CATALOG[k])
        (ko if miss else ok).append(k if not miss else (k, miss))  # type: ignore[arg-type]
    return ok, ko


def advise(df: pd.DataFrame, question: str) -> KPIAdvice:
    from src.ai.intent_parser import norm

    t = norm(question)
    best, best_score = TOPICS[-1], 0
    for topic in TOPICS:
        score = sum(1 for kw in topic[1] if kw in t)
        if score > best_score:
            best, best_score = topic, score
    ok, ko = check_kpis(df, best[2])
    return KPIAdvice(topic=best[0], available=ok, unavailable=ko)
