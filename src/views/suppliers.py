"""Supplier Intelligence : classement des fournisseurs par risque et fiche détaillée."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.analytics.kpi_engine import compute_by, compute_kpi
from src.analytics.supplier_scoring import FACTOR_LABELS as SUP_FACTORS
from src.views.common import Ctx, render_recs
from src.visualization import dashboard as viz

LEVELS = ["critique", "élevé", "modéré", "faible"]


def render(ctx: Ctx) -> None:
    ui.page_header("🏭 Fournisseurs", "Qui livre de façon fiable, qui demande de la vigilance ? "
                   "Le score est lissé selon le nombre d'observations : peu d'historique = confiance faible.")
    sc = ctx.suppliers()
    if sc.empty:
        ui.empty_state("Aucune donnée fournisseur avec les filtres actuels.", "Élargissez les filtres dans la barre latérale.")
        return
    cnt = sc["level"].value_counts()
    cols = st.columns(4)
    for col, lvl in zip(cols, LEVELS, strict=True):
        with col, st.container(border=True):
            st.metric(ui.badge(lvl), int(cnt.get(lvl, 0)))

    t_rank, t_card = st.tabs(["Classement", "Fiche d'un fournisseur"])
    with t_rank:
        lv = st.multiselect("Filtrer par niveau de risque", LEVELS, default=[], key="sup_lv",
                            placeholder="Tous les niveaux")
        view = sc if not lv else sc[sc["level"].isin(lv)]
        cols_ = ["rank", "supplier_name", "risk_score", "level", "confidence", "n_obs", "n_orders", "late_rate", "avg_delay",
                 "open_overdue", "unconfirmed", "drivers", "note"]
        ui.show_df(view[cols_], key="sup_tbl", height=360, level_col="Niveau")
        c1, c2 = st.columns(2)
        with c1:
            ui.show_fig(viz.fig_supplier_ranking(sc, 12), "sp_rank")
        with c2:
            ui.show_fig(viz.fig_supplier_scatter(sc), "sp_scatter")

    with t_card:
        name = st.selectbox("Fournisseur", list(sc["supplier_name"]), key="sup_sel")
        _card(ctx, sc, name)


def _card(ctx: Ctx, sc, name: str) -> None:
    sdf = ctx.fdf[ctx.fdf["supplier_name"] == name]
    row = sc[sc["supplier_name"] == name].iloc[0]
    k1, k2 = st.columns([1, 3])
    with k1, st.container(border=True):
        st.metric("Score de risque", f"{row['risk_score']:.0f}/100", help="Score lissé (0–100).")
        st.markdown(f"Niveau : **{ui.badge(row['level'])}**  \nConfiance : **{row['confidence']}** ({row['n_obs']} observations)")
        if row["note"]:
            st.warning(row["note"])
        w = ctx.settings.supplier_weights()
        contrib = {SUP_FACTORS[k]: row[f"f_{k}"] * w[k] for k in w}
        fig = go.Figure(go.Bar(x=list(contrib.values()), y=list(contrib.keys()), orientation="h", marker_color=viz.PALETTE["accent"]))
        ui.show_fig(viz._layout(fig, "Ce qui compose le score (points)", 260), "sp_factors", card=False)
    with k2:
        ui.metric_cards([compute_kpi(sdf, k, ctx.settings, source_df=ctx.df) for k in
                         ["otd", "late_rate", "avg_delay", "complete_rate", "avg_lead_time", "unconfirmed_orders"]], key="sp_k",
                        per_row=3)
        t = compute_by(sdf, "otd", "promised_month", ctx.settings)
        ui.show_fig(viz.fig_kpi(t, "promised_month", "mois", "OTD", "%", "line"), "sp_trend")
    t1, t2, t3 = st.tabs(["Historique des commandes", "Recommandations", "Anomalies"])
    with t1:
        hist = sdf.sort_values("promised_date", ascending=False)[
            ["order_id", "line_id", "order_date", "promised_date", "actual_delivery_date", "status_label", "qty_ordered",
             "qty_received", "delay_days", "criticality_label", "delay_reason"]].head(200)
        ui.show_df(hist, key="sp_hist")
        st.caption("200 dernières lignes de commande de ce fournisseur.")
    with t2:
        recs = [r for r in ctx.recs() if name in (r.entity, r.problem) or name in r.problem]
        if recs:
            render_recs(recs, ctx.store, "sp_rec")
        else:
            st.info("Aucune recommandation pour ce fournisseur.")
    with t3:
        an = ctx.anomalies()
        mine = an[(an["entity"] == name) | an["detail"].str.startswith(name)] if not an.empty else an
        if mine.empty:
            st.info("Aucun signal d'anomalie.")
        else:
            ui.show_df(mine[["severity", "type_label", "date", "detail", "evidence", "method"]], key="sp_anom")
