"""Actions & alertes : recommandations à valider, suivi des actions, alertes simulées."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import ui
from src.analytics.kpi_engine import compute_kpi
from src.storage import ACTION_STATUSES
from src.views.common import Ctx, render_recs


def render(ctx: Ctx) -> None:
    ui.page_header("✅ Actions", "Les recommandations du moteur, à valider par un humain, puis le suivi de ce qui a été décidé. "
                   "Aucune action réelle (e-mail, commande) n'est exécutée par le POC.")
    t1, t2, t3 = st.tabs(["Recommandations proposées", "Suivi des actions", "Alertes (simulation)"])
    with t1:
        recs = ctx.recs()
        if not recs:
            st.info("Aucune recommandation.")
        else:
            st.markdown(f"{len(recs)} recommandation(s) — les plus prioritaires d'abord.")
            render_recs(recs, ctx.store, "act_rec")
    with t2:
        _follow(ctx)
    with t3:
        _alerts(ctx)


def _follow(ctx: Ctx) -> None:
    store = ctx.store
    acts = store.list_actions()
    rate, n = store.followed_rate()
    c1, c2, c3 = st.columns(3)
    for col, (label, val, hlp) in zip((c1, c2, c3), [
        ("Actions suivies", len(acts), None),
        ("Taux de recommandations suivies", f"{rate:.0f} %" if rate is not None else "n/d",
         "(validées + en cours + résolues) / (toutes les recommandations examinées)"),
        ("Examinées", n, None),
    ], strict=True):
        with col, st.container(border=True):
            st.metric(label, val, help=hlp)
    if not acts:
        st.info("Aucune action suivie. Ajoutez des recommandations depuis l'onglet précédent.")
        return
    tbl = pd.DataFrame(acts)[["id", "priority", "entity", "title", "status", "owner", "comment", "rejection_reason",
                              "created_at", "closed_at"]]
    st.dataframe(tbl, width="stretch", hide_index=True, key="act_tbl")
    ui.section("Traiter une recommandation")
    sel = st.selectbox("Action", [a["id"] for a in acts], format_func=lambda i: next(
        f"{a['entity']} — {a['title']}" for a in acts if a["id"] == i), key="act_sel")
    cur = next(a for a in acts if a["id"] == sel)
    with st.form("act_form"):
        f1, f2 = st.columns(2)
        status = f1.selectbox("Statut", ACTION_STATUSES, index=ACTION_STATUSES.index(cur["status"]))
        owner = f2.text_input("Responsable", cur["owner"] or "")
        comment = st.text_area("Commentaire", cur["comment"] or "")
        reason = st.text_input("Motif de rejet (obligatoire si rejetée)", cur["rejection_reason"] or "")
        if st.form_submit_button("Enregistrer", type="primary"):
            try:
                store.update_action(sel, status=status, owner=owner, comment=comment, rejection_reason=reason)
                st.success("Action mise à jour (historique conservé).")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.markdown("**Historique des modifications**")
    st.dataframe(pd.DataFrame(store.action_history(sel)), width="stretch", hide_index=True, key="act_hist")


def _alerts(ctx: Ctx) -> None:
    st.markdown("Seuils d'alerte configurables (valeurs à valider avec les responsables). **Simulation : aucun envoi réel.**")
    c1, c2, c3 = st.columns(3)
    otd_thr = c1.number_input("Alerte si OTD (%) <", 0, 100, 70)
    risk_thr = c2.number_input("Alerte si risque fournisseur ≥", 0, 100, 50)
    over_thr = c3.number_input("Alerte si commandes en retard ≥", 0, 1000, 10)
    alerts = []
    s, f, df = ctx.settings, ctx.fdf, ctx.df
    otd = compute_kpi(f, "otd", s, source_df=df)
    if otd.value is not None and otd.value < otd_thr:
        alerts.append(("🔴", f"OTD global {otd.value:.1f} % < {otd_thr} % (n={otd.n_obs})"))
    sc = ctx.suppliers()
    for _, r in sc[(sc["risk_score"] >= risk_thr) & (sc["n_obs"] >= s.min_obs)].iterrows():
        alerts.append(("🟠", f"{r['supplier_name']} : risque {r['risk_score']:.0f}/100 ({r['level']}, n={r['n_obs']})"))
    od = compute_kpi(f, "overdue_orders", s, source_df=df)
    if od.value is not None and od.value >= over_thr:
        alerts.append(("🟠", f"{od.value:.0f} commandes en retard (seuil {over_thr})"))
    if alerts:
        for ic, msg in alerts:
            st.warning(f"{ic} {msg} — *alerte simulée, aucun message envoyé*")
    else:
        st.success("Aucune alerte avec ces seuils.")
