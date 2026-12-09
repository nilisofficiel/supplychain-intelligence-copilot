"""Anomalies, causes racines, simulation de scénario, estimation historique (la prédiction ML est hors POC)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.analytics.root_cause import DISCLAIMER as RC_DISCLAIMER
from src.analytics.root_cause import delay_reasons, root_cause_table, wilson_interval
from src.analytics.simulation import simulate_supplier_delay
from src.views.common import Ctx
from src.visualization import dashboard as viz


def render(ctx: Ctx) -> None:
    ui.page_header("🚨 Anomalies & causes", "Ce qui sort de l'ordinaire, ce qui est associé aux retards, "
                   "et ce qui se passerait si un fournisseur prenait du retard.")
    t1, t2, t3, t4 = st.tabs(["Anomalies détectées", "Causes possibles des retards", "Et si… (simulation)",
                              "Estimation (pas de prédiction)"])
    with t1:
        _anomalies(ctx)
    with t2:
        _causes(ctx)
    with t3:
        _simulation(ctx)
    with t4:
        _estimation(ctx)


def _anomalies(ctx: Ctx) -> None:
    an = ctx.anomalies()
    if an.empty:
        st.success("Aucune anomalie détectée.")
        return
    c1, c2 = st.columns(2)
    types = c1.multiselect("Types", sorted(an["type_label"].unique()), key="an_t", placeholder="Tous les types")
    sev = c2.multiselect("Sévérité", ["élevé", "modéré", "faible"], default=["élevé", "modéré"], key="an_s")
    v = an
    if types:
        v = v[v["type_label"].isin(types)]
    if sev:
        v = v[v["severity"].isin(sev)]
    counts = an.groupby(["type_label", "severity"]).size().reset_index(name="n")
    fig = go.Figure()
    for s_, col in zip(["élevé", "modéré", "faible"], [viz.PALETTE["bad"], viz.PALETTE["warn"], viz.PALETTE["grey"]], strict=True):
        c = counts[counts["severity"] == s_]
        fig.add_bar(x=c["type_label"], y=c["n"], name=s_, marker_color=col)
    fig.update_layout(barmode="stack")
    ui.show_fig(viz._layout(fig, "Signaux par type et par sévérité", 320), "an_chart")
    ui.show_df(v[["severity", "type_label", "entity", "date", "detail", "evidence", "method"]], key="an_tbl", height=420)
    st.caption("Méthodes : règles métier, IQR (k=3), z-score, fenêtres glissantes de 90 jours, Isolation Forest (si n ≥ 300 réceptions). "
               "Un signal est un point de revue ; des faux positifs sont possibles.")


def _causes(ctx: Ctx) -> None:
    st.info(RC_DISCLAIMER)
    rc = root_cause_table(ctx.fdf, ctx.settings)
    if rc.empty:
        st.warning("Données insuffisantes.")
    else:
        only = st.toggle("Afficher uniquement les écarts significatifs", value=True, key="rc_only")
        ui.show_df(rc[rc["signal"] != "—"] if only else rc, key="rc_tbl", height=360)
    dr = delay_reasons(ctx.fdf)
    if not dr.empty:
        fig = go.Figure(go.Bar(x=dr["retards"], y=dr["motif_déclaré"], orientation="h", marker_color=viz.PALETTE["accent"]))
        fig.update_yaxes(autorange="reversed")
        ui.show_fig(viz._layout(fig, "Motifs de retard DÉCLARÉS (non vérifiés)", 300), "rc_reasons")


def _simulation(ctx: Ctx) -> None:
    st.markdown("**Et si un fournisseur livrait N jours plus tard que prévu ?**")
    open_sup = sorted(ctx.fdf[ctx.fdf["is_open"]]["supplier_name"].unique())
    if not open_sup:
        st.info("Aucune commande ouverte à simuler.")
        return
    c1, c2 = st.columns(2)
    sup = c1.selectbox("Fournisseur", open_sup, key="sim_sup")
    days = c2.slider("Décalage (jours)", 1, 30, 5, key="sim_days")
    sim = simulate_supplier_delay(ctx.fdf, sup, days, ctx.settings)
    m = st.columns(4)
    for col, (label, val) in zip(m, [
        ("Commandes concernées", sim.n_orders), ("Lignes basculant en retard", sim.n_newly_late),
        ("Commandes changeant de niveau", sim.n_escalated),
        ("Valeur du solde concerné", f"{sim.exposure_value:,.0f} €".replace(",", " ") if sim.exposure_value is not None else "n/d"),
    ], strict=True):
        with col, st.container(border=True):
            st.metric(label, val)
    if not sim.changes.empty:
        ui.show_df(sim.changes.drop(columns=["niveau_avant", "niveau_après"], errors="ignore"), key="sim_tbl")
    for lim in sim.limits:
        st.warning(lim)


def _estimation(ctx: Ctx) -> None:
    import pandas as pd

    st.warning("**Prédiction ML : volontairement hors du périmètre du POC.** Un modèle prédictif ne sera proposé qu'après "
               "validation de la qualité, du volume et de la représentativité des données, avec une évaluation sur des "
               "données séparées dans le temps.")
    st.markdown("En attendant, voici une **estimation historique** (pas une prédiction) : taux de retard observé par "
                "fournisseur avec son intervalle de confiance à 95 % (Wilson). Un intervalle large = peu d'observations.")
    ev = ctx.fdf[ctx.fdf["evaluable"]]
    rows = []
    for name, g in ev.groupby("supplier_name"):
        lo, hi = wilson_interval(int(g["is_late"].sum()), len(g))
        rows.append({"supplier_name": name, "n_obs": len(g), "taux_retard_observé_%": round(g["is_late"].mean() * 100, 1),
                     "IC95_bas_%": round(lo * 100, 1), "IC95_haut_%": round(hi * 100, 1)})
    if not rows:
        st.info("Pas assez d'observations.")
        return
    ui.show_df(pd.DataFrame(rows).sort_values("taux_retard_observé_%", ascending=False), key="est_tbl", height=360)
