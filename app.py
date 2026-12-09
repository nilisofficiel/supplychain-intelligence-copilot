"""SupplyChain Intelligence Copilot — POC (données synthétiques). Point d'entrée Streamlit.

L'interface ne calcule rien : elle appelle le moteur analytique déterministe (src/analytics) et le Copilot (src/ai).
Chaque page vit dans src/views/.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src import theme
from src.ai.llm import LLMClient
from src.config import RULES_VERSION, Settings
from src.data.processor import resolve_as_of
from src.views import (
    actions,
    anomalies,
    assistant,
    dash_page,
    data_page,
    help_page,
    home,
    nav,
    orders,
    reports,
    suppliers,
)
from src.views.common import Ctx, cached_enrich, get_store, ss, synthetic_dataset

load_dotenv()
st.set_page_config(page_title="SupplyChain Intelligence Copilot", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject()


# --------------------------------------------------------------------------- barre latérale
def _reset_filters(ds_key: str) -> None:
    for prefix in ("per_", "sup_", "cat_", "st_"):
        st.session_state.pop(f"{prefix}{ds_key}", None)


def _llm_client() -> None:
    key_env = os.environ.get("LLM_API_KEY", "")
    try:
        key_env = key_env or st.secrets.get("LLM_API_KEY", "")
    except Exception:
        pass
    use_llm = st.toggle("Interpréter les questions avec un LLM", value=False, key="use_llm",
                        help="Seule la question et le catalogue de KPI sont envoyés. Jamais de lignes de données.")
    user_key = st.text_input("Clé API (non enregistrée)", type="password", key="llm_key") if use_llm else ""
    st.caption("Sans LLM, un analyseur local à règles interprète les questions. Les chiffres sont **toujours** "
               "calculés par le moteur Python.")
    st.session_state["llm"] = LLMClient(api_key=user_key or key_env) if use_llm and (user_key or key_env) else None


def sidebar() -> tuple[Ctx | None, str]:
    if "nav_request" in st.session_state:  # navigation demandée par une page (avant création du widget)
        st.session_state.page = st.session_state.pop("nav_request")
    sb = st.sidebar
    sb.markdown('<p class="brand">📦 SupplyChain Copilot</p><p class="brand-sub">Achats &amp; Approvisionnement · POC</p>',
                unsafe_allow_html=True)
    page = sb.radio("Navigation", nav.PAGES, key="page", captions=[c for _, c in nav.NAV], label_visibility="collapsed")

    ds = ss("ds", None) or synthetic_dataset()
    st.session_state.ds = ds
    sb.divider()
    sb.markdown(f'<div class="ds-card"><b>Jeu de données</b><br>{ds.name}<br>'
                f'<span style="color:#6a7a8a">{ds.report.n_rows} lignes · qualité {ds.report.global_score:.0f}/100</span></div>',
                unsafe_allow_html=True)
    if ds.source != "synthetic" and sb.button("↩️ Revenir aux données synthétiques", width="stretch"):
        st.session_state.ds = synthetic_dataset()
        st.rerun()

    if ds.norm_df.empty:
        sb.warning("Aucun jeu valide chargé.")
        return None, page

    default_asof = resolve_as_of(ds.norm_df).date()
    with sb.expander("⚙️ Paramètres de calcul (avancé)"):
        as_of = st.date_input("Date de référence", value=default_asof, key=f"asof_{ds.key}",
                              help="Les retards sont évalués à cette date.")
        tol = st.number_input("Tolérance de livraison (jours)", 0, 30, 0, key="tol")
        soon = st.number_input("Échéance proche (jours)", 1, 60, 7, key="soon")
        min_obs = st.number_input("Observations minimales par KPI", 1, 100, 5, key="minobs",
                                  help="En dessous, le calcul est bloqué (données insuffisantes).")
        st.caption("Pondérations du score de risque fournisseur (hypothèses POC, normalisées)")
        w1 = st.slider("Historique des retards", 0.0, 1.0, 0.40, 0.05, key="w1")
        w2 = st.slider("Fréquence des retards", 0.0, 1.0, 0.25, 0.05, key="w2")
        w3 = st.slider("Commandes ouvertes", 0.0, 1.0, 0.20, 0.05, key="w3")
        w4 = st.slider("Confirmations manquantes", 0.0, 1.0, 0.15, 0.05, key="w4")
        st.caption("Pondérations du score de risque commande")
        o1 = st.slider("Retard constaté", 0.0, 1.0, 0.25, 0.05, key="o1")
        o2 = st.slider("Proximité de l'échéance", 0.0, 1.0, 0.15, 0.05, key="o2")
        o3 = st.slider("Criticité", 0.0, 1.0, 0.15, 0.05, key="o3")
        o4 = st.slider("Risque fournisseur", 0.0, 1.0, 0.20, 0.05, key="o4")
        o5 = st.slider("Quantité restante", 0.0, 1.0, 0.10, 0.05, key="o5")
        o6 = st.slider("Absence de confirmation", 0.0, 1.0, 0.15, 0.05, key="o6")
    settings = Settings(as_of=as_of, tolerance_days=int(tol), due_soon_days=int(soon), min_obs=int(min_obs),
                        w_history=w1, w_frequency=w2, w_open=w3, w_confirm=w4,
                        ow_delay=o1, ow_proximity=o2, ow_criticality=o3, ow_supplier=o4, ow_quantity=o5, ow_confirmation=o6)
    sjson = settings.model_dump_json()
    df = cached_enrich(ds.key, sjson, ds.norm_df)
    as_of_ts = pd.Timestamp(as_of)
    df.attrs["as_of"] = as_of_ts

    dmin, dmax = df["promised_date"].min().date(), df["promised_date"].max().date()
    period = st.session_state.get(f"per_{ds.key}", (dmin, dmax))
    sup_sel = st.session_state.get(f"sup_{ds.key}", [])
    cat_sel = st.session_state.get(f"cat_{ds.key}", [])
    st_sel = st.session_state.get(f"st_{ds.key}", [])
    active = bool(sup_sel or cat_sel or st_sel or (isinstance(period, tuple) and len(period) == 2 and period != (dmin, dmax)))
    if active:
        sb.caption("🔎 Filtres actifs")
    with sb.expander("🔎 Filtres"):
        st.caption("S'appliquent à toutes les pages.")
        period = st.date_input("Échéance promise entre", value=(dmin, dmax), min_value=dmin, max_value=dmax, key=f"per_{ds.key}")
        sup_sel = st.multiselect("Fournisseurs", sorted(df["supplier_name"].dropna().unique()), key=f"sup_{ds.key}",
                                 placeholder="Tous")
        cat_sel = st.multiselect("Catégories", sorted(df["category"].dropna().unique()), key=f"cat_{ds.key}", placeholder="Toutes")
        st_sel = st.multiselect("Statuts", sorted(df["status_label"].dropna().unique()), key=f"st_{ds.key}", placeholder="Tous")
        st.button("Réinitialiser les filtres", key="reset_filters", on_click=_reset_filters, args=(ds.key,), width="stretch")
    fdf = df
    if isinstance(period, tuple) and len(period) == 2:
        fdf = fdf[(fdf["promised_date"].dt.date >= period[0]) & (fdf["promised_date"].dt.date <= period[1])]
    if sup_sel:
        fdf = fdf[fdf["supplier_name"].isin(sup_sel)]
    if cat_sel:
        fdf = fdf[fdf["category"].isin(cat_sel)]
    if st_sel:
        fdf = fdf[fdf["status_label"].isin(st_sel)]
    fdf = fdf.copy()
    fdf.attrs["as_of"] = as_of_ts
    fkey = f"{ds.key}|{sjson}|{period}|{sup_sel}|{cat_sel}|{st_sel}"

    with sb.expander("🤖 IA générative (optionnelle)"):
        _llm_client()
    sb.caption(f"Règles de calcul : `{RULES_VERSION}`")
    return Ctx(ds, settings, df, fdf, fkey, get_store()), page


# --------------------------------------------------------------------------- routeur
PAGE_RENDERERS = {
    nav.HOME: home.render,
    nav.DASH: dash_page.render,
    nav.ASSISTANT: assistant.render,
    nav.SUPPLIERS: suppliers.render,
    nav.ORDERS: orders.render,
    nav.ANOMALIES: anomalies.render,
    nav.ACTIONS: actions.render,
    nav.REPORTS: reports.render,
    nav.HELP: help_page.render,
}


def main() -> None:
    ctx, page = sidebar()
    if ctx is None:
        data_page.render(ss("ds", None) or synthetic_dataset(), Settings())
        return
    if page == nav.DATA:
        data_page.render(ctx.ds, ctx.settings, ctx)
        return
    st.markdown('<div class="poc-banner">⚠️ <b>POC</b> sur données <b>synthétiques</b> — non validé par l\'entreprise. '
                "Les scores sont des hypothèses pondérées, pas des probabilités. Décisions soumises à validation humaine.</div>",
                unsafe_allow_html=True)
    if ctx.fdf.empty:
        st.warning("Aucune ligne avec les filtres actuels.")
        st.button("Réinitialiser les filtres", key="reset_empty", on_click=_reset_filters, args=(ctx.ds.key,))
        return
    PAGE_RENDERERS.get(page, home.render)(ctx)


main()
