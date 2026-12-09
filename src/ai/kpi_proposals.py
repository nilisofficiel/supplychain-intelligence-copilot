"""Génération de NOUVEAUX KPI (CDC §5.2) à partir de gabarits sûrs.

Le système propose, définit, teste sur les données, explique ses limites — mais n'active JAMAIS le KPI sans
validation humaine. Aucun code libre : seulement des gabarits paramétrés (pas d'exécution de code généré).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.analytics.kpi_engine import CATALOG, KPIDef, KPIValue, register_kpi
from src.config import Settings

TEMPLATES = ("delay_drift", "delay_variability", "severe_delay_share")


class KPIProposal(BaseModel):
    id: str
    name: str
    template: str
    params: dict = Field(default_factory=dict)
    formula: str
    fields: list[str]
    unit: str
    relevance: str
    limits: str
    status: str = "proposé — en attente de validation humaine"
    test_overall: float | None = None
    test_by_supplier: list[dict] = Field(default_factory=list)
    test_note: str = ""


# ------------------------------------------------------------------ calcul des gabarits

def _slope_days_per_month(df: pd.DataFrame) -> tuple[float | None, int]:
    ev = df[df["evaluable"] & df["delay_days"].notna()]
    if len(ev) < 6 or (ev["promised_date"].max() - ev["promised_date"].min()).days < 90:
        return None, len(ev)
    x = (ev["promised_date"] - ev["promised_date"].min()).dt.days.to_numpy(dtype=float) / 30.4
    y = ev["delay_days"].to_numpy(dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    return slope, len(ev)


def make_fn(template: str, params: dict):
    if template == "delay_drift":
        def fn(df: pd.DataFrame, s: Settings) -> KPIValue:
            v, n = _slope_days_per_month(df)
            return KPIValue(v, n, note="" if v is not None else "Historique < 90 jours ou < 6 observations.")
        return fn
    if template == "delay_variability":
        def fn(df: pd.DataFrame, s: Settings) -> KPIValue:  # type: ignore[misc]
            ev = df[df["evaluable"] & df["delay_days"].notna()]
            return KPIValue(float(ev["delay_days"].std()) if len(ev) >= 3 else None, len(ev))
        return fn
    if template == "severe_delay_share":
        thr = float(params.get("days", 7))

        def fn(df: pd.DataFrame, s: Settings) -> KPIValue:  # type: ignore[misc]
            ev = df[df["evaluable"] & df["delay_days"].notna()]
            return KPIValue(float((ev["delay_days"] > thr).mean() * 100) if len(ev) else None, len(ev))
        return fn
    raise ValueError(f"Gabarit inconnu : {template}")


def proposal_to_kpidef(p: KPIProposal) -> KPIDef:
    return KPIDef(
        id=p.id, name=p.name, family="KPI ajoutés (validés)", definition=p.relevance, formula=p.formula,
        fields=tuple(p.fields), unit=p.unit, exclusions="Mêmes exclusions que l'OTD (annulées, non échues, non imputables).",
        limits=p.limits, kind="mean" if p.template != "severe_delay_share" else "rate",
        fn=make_fn(p.template, p.params), higher_is_better=False, custom=True)


def activate(p: KPIProposal) -> KPIDef:
    """À n'appeler qu'après validation humaine explicite."""
    d = proposal_to_kpidef(p)
    register_kpi(d)
    return d


# ------------------------------------------------------------------ proposition

def propose_kpi(question: str, df: pd.DataFrame, settings: Settings | None = None) -> KPIProposal | None:
    from src.ai.intent_parser import norm

    s = settings or Settings()
    t = norm(question)
    if re.search(r"progressiv|de moins en moins|derive|degrad|se deteriore|tendance|pente|empire|dans le temps", t):
        p = KPIProposal(
            id="delay_drift", name="Dérive des délais (jours de retard / mois)", template="delay_drift", unit="j/mois",
            formula="pente d'une régression linéaire (MCO) du retard (jours) sur la date promise, en jours par mois",
            fields=["promised_date", "actual_delivery_date"],
            relevance="Mesure si le retard d'un fournisseur s'aggrave (pente > 0) ou s'améliore (pente < 0) "
                      "dans le temps, indépendamment de son niveau moyen.",
            limits="Nécessite ≥ 90 jours d'historique et ≥ 6 observations ; sensible aux valeurs extrêmes ; "
                   "une pente n'explique pas la cause.")
    elif re.search(r"variab|irregulier|instab|dispersion|imprevisib|regulier", t):
        p = KPIProposal(
            id="delay_variability", name="Variabilité du retard (écart-type, jours)", template="delay_variability",
            unit="j", formula="écart-type du retard (jours) sur les livraisons évaluables", fields=["promised_date",
                                                                                                 "actual_delivery_date"],
            relevance="Un fournisseur imprévisible complique la planification même si son retard moyen est modéré.",
            limits="≥ 3 observations ; dépend de la distribution (retards ponctuels très longs).")
    elif re.search(r"graves?|gravit\w*|severe|importants?|longs?|plus de \w+ jours", t):
        m = re.search(r"plus de (\d+|une|deux|trois|cinq|sept|dix|quinze) jours?", t)
        words = {"une": 1, "deux": 2, "trois": 3, "cinq": 5, "sept": 7, "dix": 10, "quinze": 15}
        days = int(words.get(m.group(1), m.group(1))) if m else 7
        p = KPIProposal(
            id=f"severe_delay_{days}j", name=f"Part des retards > {days} jours", template="severe_delay_share",
            params={"days": days}, unit="%",
            formula=f"livraisons évaluables avec retard > {days} j / livraisons évaluables × 100",
            fields=["promised_date", "actual_delivery_date"],
            relevance=f"Isole les retards sévères (> {days} j), plus pénalisants que les petits retards.",
            limits=f"Le seuil de {days} jours est une hypothèse à valider avec le métier.")
    else:
        return None

    # test sur les données disponibles
    fn = make_fn(p.template, p.params)
    overall = fn(df, s)
    p.test_overall = overall.value
    rows = []
    for name, g in df[~df["is_cancelled"]].groupby("supplier_name"):
        r = fn(g, s)
        if r.value is not None and r.n_obs >= s.min_obs:
            rows.append({"fournisseur": name, "valeur": round(float(r.value), 2), "n": r.n_obs})
    rows.sort(key=lambda r: r["valeur"], reverse=True)
    p.test_by_supplier = rows[:10]
    p.test_note = (f"Testé sur {int(overall.n_obs)} observations ; {len(rows)} fournisseur(s) avec n ≥ {s.min_obs}."
                   if overall.value is not None else "Non calculable sur les données actuelles.")
    return p


def is_registered(kpi_id: str) -> bool:
    return kpi_id in CATALOG
