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

LEVEL_BADGE = {"faible": "🟢 faible", "modéré": "🟡 modéré", "élevé": "🟠 élevé", "critique": "🔴 critique",
               "indéterminé": "⚪ indéterminé"}
LEVEL_COLORS = {"faible": "#2e8b57", "modéré": "#e0a31f", "élevé": "#e07a1f", "critique": "#c0392b"}


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.attrs = {}  # les attrs (as_of, etc.) ne sont pas sérialisables par Streamlit
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out.rename(columns={c: COLS.get(c, c) for c in out.columns})


def level_style(df: pd.DataFrame, col: str):
    colors = {"faible": "#d5f0df", "modéré": "#fdf1c9", "élevé": "#fbdcc0", "critique": "#f6c6c0"}

    def f(v):
        return f"background-color: {colors.get(v, '')}; font-weight: 600" if v in colors else ""

    return df.style.map(f, subset=[col])


def _column_config(df: pd.DataFrame) -> dict:
    cfg: dict = {}
    for c in df.columns:
        if c in ("Score de risque", "Score brut"):
            cfg[c] = st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%.0f")
        elif c in ("Taux de retard (%)", "OTD (%)"):
            cfg[c] = st.column_config.NumberColumn(c, format="%.0f %%")
        elif pd.api.types.is_float_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(c, format="%.1f")
    return cfg


def show_df(df: pd.DataFrame, key: str | None = None, height: int | None = None, hide_index: bool = True,
            level_col: str | None = None) -> None:
    """Tableau lisible : libellés français, barres de score, niveaux colorés."""
    kw = {"height": height} if height else {}
    view = pretty(df)
    data = level_style(view, level_col) if level_col and level_col in view.columns else view
    st.dataframe(data, width="stretch", hide_index=hide_index, key=key, column_config=_column_config(view), **kw)


def show_fig(fig, key: str, card: bool = True) -> None:
    """Graphique dans une carte, sans barre d'outils Plotly (plus lisible)."""
    def draw() -> None:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})

    if card:
        with st.container(border=True):
            draw()
    else:
        draw()


def badge(level: str) -> str:
    return LEVEL_BADGE.get(level, level)


# --------------------------------------------------------------------------- mise en page
def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def empty_state(message: str, hint: str = "") -> None:
    with st.container(border=True):
        st.markdown(f"**{message}**")
        if hint:
            st.caption(hint)


def metric_cards(cards: list[KPIResult], prev: list[KPIResult] | None = None, key: str = "m", per_row: int = 4) -> None:
    """Cartes d'indicateurs : valeur, variation éventuelle, volume d'observations, définition au survol."""
    if not cards:
        return
    per_row = max(1, min(per_row, len(cards)))
    for start in range(0, len(cards), per_row):
        cols = st.columns(per_row)
        for j, c in enumerate(cards[start:start + per_row]):
            i = start + j
            kd = CATALOG[c.kpi_id]
            delta = None
            if prev and i < len(prev) and c.value is not None and prev[i].value is not None \
                    and c.unit in ("%", "j", "/100", "pts", "u"):
                d = c.value - prev[i].value
                delta = f"{d:+.1f}" if c.unit != "u" else f"{d:+.0f}"
            with cols[j], st.container(border=True):
                st.metric(kd.name, c.display(), delta=delta, delta_color="inverse" if kd.higher_is_better is False else "normal",
                          help=f"{kd.definition}\n\nFormule : {kd.formula}\n\nExclusions : {kd.exclusions}\n\nLimites : {kd.limits}")
                if not c.available or c.value is None:
                    st.caption(f"⚠️ {c.note}")
                elif kd.kind in ("rate", "mean", "score"):
                    st.caption(f"Sur {c.n_obs} observations" + (f" · {c.n_excluded} exclues" if c.n_excluded else ""))
                else:
                    st.caption(kd.family)


def order_levels(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.assign(_o=df[col].map(LEVEL_ORDER)).sort_values("_o", ascending=False).drop(columns="_o")
