"""Composants Streamlit partagés (affichage uniquement : aucun calcul métier)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics.kpi_engine import CATALOG, DIMENSIONS, KPIResult
from src.config import LEVEL_ORDER

COLS = {
    "rank": "Rang", "supplier_name": "Fournisseur", "risk_score": "Score de risque", "raw_score": "Score brut",
    "level": "Niveau", "confidence": "Confiance", "n_obs": "Observations", "n_orders": "Commandes",
    "late_rate": "Taux de retard (%)", "avg_delay": "Retard moyen (j)", "late_6m": "Retards (6 mois)",
    "open_lines": "Lignes ouvertes", "open_overdue": "Ouvertes en retard", "unconfirmed": "Sans confirmation",
    "f_history": "Facteur historique", "f_frequency": "Facteur fréquence", "f_open": "Facteur ouvertes",
    "f_confirm": "Facteur confirmation", "drivers": "Facteurs principaux", "note": "Remarque",
    "order_id": "Commande", "priority": "Priorité", "criticality_label": "Criticité", "overdue_days": "Retard (j)",
    "days_to_due": "Jours avant échéance", "remaining_qty": "Quantité restante", "value_remaining": "Valeur restante (€)",
    "missing_confirmation": "Sans confirmation", "blocked": "Bloquée", "missing_info": "Informations manquantes",
    "lines": "Lignes", "promised_date": "Échéance", "severity": "Sévérité", "type_label": "Type", "entity": "Entité",
    "date": "Date", "detail": "Détail", "evidence": "Éléments justificatifs", "method": "Méthode",
}
COLS.update({k: v for k, v in DIMENSIONS.items()})


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.attrs = {}  # les attrs (as_of, etc.) ne sont pas sérialisables par Streamlit
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out.rename(columns={c: COLS.get(c, c) for c in out.columns})


def show_df(df: pd.DataFrame, key: str | None = None, height: int | None = None, hide_index: bool = True) -> None:
    kw = {"height": height} if height else {}
    st.dataframe(pretty(df), width="stretch", hide_index=hide_index, key=key, **kw)


def show_fig(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key)


LEVEL_BADGE = {"faible": "🟢 faible", "modéré": "🟡 modéré", "élevé": "🟠 élevé", "critique": "🔴 critique",
               "indéterminé": "⚪ indéterminé"}


def badge(level: str) -> str:
    return LEVEL_BADGE.get(level, level)


def level_style(df: pd.DataFrame, col: str):
    colors = {"faible": "#d5f0df", "modéré": "#fdf1c9", "élevé": "#fbdcc0", "critique": "#f6c6c0"}

    def f(v):
        return f"background-color: {colors.get(v, '')}" if v in colors else ""

    return df.style.map(f, subset=[col])


def metric_cards(cards: list[KPIResult], prev: list[KPIResult] | None = None, key: str = "m") -> None:
    if not cards:
        return
    cols = st.columns(min(len(cards), 4))
    for i, c in enumerate(cards):
        col = cols[i % len(cols)]
        kd = CATALOG[c.kpi_id]
        delta = None
        if prev and i < len(prev) and c.value is not None and prev[i].value is not None and c.unit in ("%", "j", "/100", "pts", "u"):
            d = c.value - prev[i].value
            delta = f"{d:+.1f}" if c.unit != "u" else f"{d:+.0f}"
        col.metric(kd.name, c.display(), delta=delta, delta_color="inverse" if kd.higher_is_better is False else "normal",
                   help=f"{kd.definition}\n\nFormule : {kd.formula}\n\nExclusions : {kd.exclusions}\n\nLimites : {kd.limits}")
        if not c.available:
            col.caption(f"⚠️ {c.note}")
        elif c.value is None:
            col.caption(f"⚠️ {c.note}")
        else:
            col.caption(f"n = {c.n_obs} · {c.n_excluded} exclues")


def order_levels(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.assign(_o=df[col].map(LEVEL_ORDER)).sort_values("_o", ascending=False).drop(columns="_o")
