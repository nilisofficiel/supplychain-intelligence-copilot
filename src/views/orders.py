"""Order Intelligence : commandes ouvertes classées par priorité de relance."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.analytics.order_scoring import FACTOR_LABELS as ORDER_FACTORS
from src.views.common import Ctx, render_recs
from src.visualization import dashboard as viz

LEVELS = ["critique", "élevé", "modéré", "faible"]


def render(ctx: Ctx) -> None:
    ui.page_header("📦 Commandes", "Quelles commandes ouvertes faut-il relancer en premier ? La priorité combine le score "
                   "pondéré et des règles d'urgence ; elle appelle une relance ou une revue, jamais une action automatique.")
    orders = ctx.orders()
    if orders.empty:
        ui.empty_state("Aucune commande ouverte avec les filtres actuels.", "Élargissez les filtres dans la barre latérale.")
        return
    cnt = orders["priority"].value_counts()
    cols = st.columns(5)
    with cols[0], st.container(border=True):
        st.metric("Commandes ouvertes", len(orders))
    for i, lvl in enumerate(LEVELS):
        with cols[i + 1], st.container(border=True):
            st.metric(ui.badge(lvl), int(cnt.get(lvl, 0)))

    t_list, t_watch = st.tabs(["À traiter", "Autres points de vigilance"])
    with t_list:
        c1, c2 = st.columns(2)
        pr = c1.multiselect("Priorité", LEVELS, default=["critique", "élevé"], key="ord_pr")
        sup = c2.multiselect("Fournisseur", sorted(orders["supplier_name"].unique()), key="ord_sup",
                             placeholder="Tous les fournisseurs")
        view = orders[orders["priority"].isin(pr)] if pr else orders
        if sup:
            view = view[view["supplier_name"].isin(sup)]
        cols_ = ["rank", "order_id", "supplier_name", "priority", "risk_score", "criticality_label", "overdue_days",
                 "days_to_due", "remaining_qty", "value_remaining", "missing_confirmation", "blocked", "drivers", "missing_info"]
        ui.show_df(view[cols_], key="ord_tbl", height=380, level_col="Priorité")
        if view.empty:
            st.info("Aucune commande ne correspond à ces filtres.")
        else:
            _detail(ctx, orders, view)
    with t_watch:
        fdf = ctx.fdf
        a, b, c = st.tabs(["Sans confirmation", "Livraisons partielles", "Bloquées"])
        with a:
            x = fdf[fdf["missing_confirmation"]][["order_id", "supplier_name", "order_date", "promised_date", "age_days", "criticality_label"]]
            ui.show_df(x.sort_values("age_days", ascending=False), key="ord_unc")
        with b:
            x = fdf[fdf["is_partial"]][["order_id", "supplier_name", "promised_date", "qty_ordered", "qty_received", "status_label"]]
            ui.show_df(x, key="ord_part")
        with c:
            x = fdf[fdf["is_open"] & fdf["blocked"]][["order_id", "supplier_name", "promised_date", "remaining_qty", "criticality_label"]]
            if len(x):
                ui.show_df(x, key="ord_blk")
            else:
                st.info("Aucune commande bloquée.")


def _detail(ctx: Ctx, orders, view) -> None:
    ui.section("Détail d'une commande")
    oid = st.selectbox("Commande", list(view["order_id"]), key="ord_sel")
    o = orders[orders["order_id"] == oid].iloc[0]
    c1, c2 = st.columns([2, 3])
    with c1, st.container(border=True):
        st.metric("Score de risque de la commande", f"{o['risk_score']:.0f}/100")
        st.markdown(f"Priorité : **{ui.badge(o['priority'])}** · Fournisseur : **{o['supplier_name']}**")
        st.markdown(f"Facteurs : {o['drivers']}")
        if o["missing_info"]:
            st.warning(f"Informations manquantes : {o['missing_info']}")
    with c2:
        w = ctx.settings.order_weights()
        contrib = {ORDER_FACTORS[k]: o["factors"][k] * w[k] for k in w}
        fig = go.Figure(go.Bar(x=list(contrib.values()), y=list(contrib.keys()), orientation="h", marker_color=viz.PALETTE["primary"]))
        ui.show_fig(viz._layout(fig, "Ce qui compose le score (points)", 290), "ord_factors")
    ui.show_df(ctx.fdf[ctx.fdf["order_id"] == oid][["order_id", "line_id", "supplier_name", "promised_date", "status_label",
                                                    "qty_ordered", "qty_received", "remaining_qty", "criticality_label",
                                                    "is_confirmed", "blocked"]], key="ord_lines")
    recs = [r for r in ctx.recs() if r.entity == oid]
    if recs:
        render_recs(recs, ctx.store, "ord_rec")
