"""Page d'accueil : comprendre l'application en une minute et voir l'essentiel."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.analytics.kpi_engine import compute_kpi
from src.views import nav
from src.views.common import Ctx, ask_bar, goto

HOME_EXAMPLES = [
    "Quels fournisseurs sont les plus à risque ?",
    "Quelles commandes faut-il relancer ?",
    "Génère une synthèse des risques de cette période",
]


def _headline(ctx: Ctx) -> list[str]:
    """Phrases factuelles construites à partir des chiffres calculés par le moteur (aucun LLM)."""
    s, f, df = ctx.settings, ctx.fdf, ctx.df
    out: list[str] = []
    od = compute_kpi(f, "overdue_orders", s, source_df=df)
    soon = compute_kpi(f, "due_soon_orders", s, source_df=df)
    if od.value is not None:
        out.append(f"**{od.value:.0f} commande(s)** ont dépassé leur échéance"
                   + (f" et **{soon.value:.0f}** arrivent à échéance dans les {s.due_soon_days} jours."
                      if soon.value is not None else "."))
    otd = compute_kpi(f, "otd", s, source_df=df)
    if otd.value is not None:
        out.append(f"**{otd.value:.0f} %** des livraisons évaluables sont arrivées à l'heure ({otd.n_obs} observations).")
    sc = ctx.suppliers()
    if not sc.empty:
        top = sc.iloc[0]
        out.append(f"Fournisseur le plus à surveiller : **{top['supplier_name']}** — score de risque {top['risk_score']:.0f}/100 "
                   f"({top['level']}, confiance {top['confidence']}).")
    return out


def render(ctx: Ctx) -> None:
    st.markdown(
        '<div class="hero"><h1>📦 SupplyChain Intelligence Copilot</h1>'
        "<p>Suivez vos livraisons fournisseurs, repérez ce qui risque de déraper et sachez quoi relancer en priorité. "
        "Vous posez la question en français : <b>le moteur calcule</b>, l'IA explique — aucun chiffre n'est inventé.</p></div>",
        unsafe_allow_html=True)

    ui.section("En ce moment", f"Situation au {ctx.settings.as_of:%d/%m/%Y} · {ctx.fdf['order_key'].nunique()} commandes analysées")
    ui.metric_cards([compute_kpi(ctx.fdf, k, ctx.settings, source_df=ctx.df)
                     for k in ("overdue_orders", "due_soon_orders", "otd", "high_risk_orders")], key="home_k")
    with st.container(border=True):
        st.markdown("**À retenir**")
        for line in _headline(ctx):
            st.markdown(f"- {line}")

    ui.section("Posez votre question")
    q = ask_bar("home", HOME_EXAMPLES, title="✨ Que voulez-vous savoir ?",
                subtitle="Écrivez une question ou une demande d'analyse : vous arrivez directement sur le résultat, "
                         "que vous pourrez épingler dans un tableau de bord.")
    if q:
        st.session_state.pending_q = q
        st.session_state.nav_request = nav.DASH
        st.rerun()

    ui.section("Par où commencer ?", "Trois étapes, dans l'ordre que vous voulez.")
    c1, c2, c3 = st.columns(3)
    for col, num, title, text, label, target in (
        (c1, "1", "Vérifier vos données", "Le jeu de démonstration est déjà chargé. Vous pouvez importer votre propre "
         "fichier CSV / Excel : la qualité est contrôlée avant tout calcul.", "Ouvrir « Données »", nav.DATA),
        (c2, "2", "Choisir un tableau de bord", "Quatre modèles prêts à l'emploi. Ajoutez, retirez ou déplacez des blocs, "
         "puis enregistrez votre version.", "Ouvrir « Tableaux de bord »", nav.DASH),
        (c3, "3", "Passer à l'action", "Commandes à relancer, fournisseurs à surveiller, recommandations à valider "
         "et à suivre.", "Voir « Commandes »", nav.ORDERS),
    ):
        with col, st.container(border=True):
            st.markdown(f'<span class="step-num">{num}</span> **{title}**', unsafe_allow_html=True)
            st.caption(text)
            st.button(label, key=f"home_go_{num}", on_click=goto, args=(target,), width="stretch")

    ui.section("À traiter en priorité")
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("**Commandes à relancer**")
        orders = ctx.orders()
        top = orders[orders["priority"].isin(["élevé", "critique"])].head(6) if not orders.empty else orders
        if top.empty:
            st.success("Aucune commande ouverte à priorité élevée avec les filtres actuels.")
        else:
            ui.show_df(top[["order_id", "supplier_name", "priority", "overdue_days"]], key="home_orders", level_col="Priorité")
        st.button("Voir toutes les commandes →", key="home_to_orders", on_click=goto, args=(nav.ORDERS,))
    with b, st.container(border=True):
        st.markdown("**Fournisseurs à surveiller**")
        sc = ctx.suppliers()
        if sc.empty:
            st.info("Aucun fournisseur avec les filtres actuels.")
        else:
            ui.show_df(sc.head(6)[["supplier_name", "risk_score", "level", "confidence"]], key="home_sup", level_col="Niveau")
        st.button("Voir tous les fournisseurs →", key="home_to_sup", on_click=goto, args=(nav.SUPPLIERS,))

    with st.expander("📖 Comment lire les scores et les niveaux ?"):
        st.markdown(
            '<div class="legend-row">'
            '<span><i class="dot" style="background:#2e8b57"></i><b>Faible</b> 0–29</span>'
            '<span><i class="dot" style="background:#e0a31f"></i><b>Modéré</b> 30–49</span>'
            '<span><i class="dot" style="background:#e07a1f"></i><b>Élevé</b> 50–69</span>'
            '<span><i class="dot" style="background:#c0392b"></i><b>Critique</b> 70–100</span></div>',
            unsafe_allow_html=True)
        st.markdown(
            "- **Score de risque (0–100)** : plus il est haut, plus la vigilance est justifiée. C'est une hypothèse de travail "
            "pondérée, **pas une probabilité**.\n"
            "- **Confiance** : dépend du nombre d'observations. Avec peu de commandes, le score est ramené vers la moyenne "
            "et la confiance est « faible ».\n"
            "- **OTD** : part des livraisons arrivées à la date promise (ou avant).\n"
            "- **Signal / anomalie** : un point de revue, jamais un verdict ni une preuve de faute.")
