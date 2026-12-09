"""Aide & méthode : catalogue de KPI, règles de calcul, historique des analyses rejouables, à propos."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.ai.plan import AnalysisPlan
from src.analytics.kpi_engine import CATALOG, catalog_table, missing_fields
from src.config import RULES_VERSION
from src.views.common import Ctx, get_copilot, render_answer


def render(ctx: Ctx) -> None:
    ui.page_header("❓ Aide & méthode", "Comprendre comment les chiffres sont calculés, retrouver vos analyses et connaître les limites.")
    t1, t2, t3 = st.tabs(["Catalogue de KPI", "Mes analyses (rejouables)", "À propos du POC"])
    with t1:
        _catalog(ctx)
    with t2:
        _history(ctx)
    with t3:
        _about()


def _catalog(ctx: Ctx) -> None:
    st.caption("Chaque KPI a une définition, une formule, des champs requis, des exclusions et des limites.")
    fam = st.selectbox("Famille", ["Toutes", *sorted({k.family for k in CATALOG.values()})])
    tbl = catalog_table(None if fam == "Toutes" else fam)
    avail = []
    for k in tbl["id"]:
        m = missing_fields(ctx.df, CATALOG[k])
        avail.append("✅ calculable" if not m else "⚠️ manque : " + ", ".join(m))
    tbl.insert(2, "Disponibilité", avail)
    st.dataframe(tbl.drop(columns=["id"]), width="stretch", hide_index=True, height=480, key="cat_tbl")
    with st.expander("Les 10 règles de calcul obligatoires", expanded=False):
        st.markdown("""
1. Les commandes annulées sont exclues.
2. Une livraison non échue n'est jamais un retard.
3. Sans date réelle, jamais un succès (ouverte échue = retard ; clôturée sans date = exclue).
4. Retard non imputable au fournisseur → exclu et compté.
5. Le nombre d'observations est affiché.
6. Données insuffisantes → calcul bloqué.
7. Hypothèses documentées.
8. Livraison partielle = non complète.
9. Commande ≠ ligne (granularité au choix).
10. Volumes et distributions affichés à côté des moyennes.""")


def _history(ctx: Ctx) -> None:
    hist = ctx.store.list_analyses(50)
    if not hist:
        st.info("Aucune analyse enregistrée dans cette session. Posez une question à l'IA.")
    for h in hist:
        with st.expander(f"{h['ts']} — {h['question'][:90]}  ·  {h['intent']}"):
            st.caption(f"Jeu : {h['dataset_hash']} · règles {h['rules_version']}")
            st.markdown(h["summary"][:600])
            if st.button("▶️ Rejouer sur les données actuelles", key=f"rp_{h['id']}"):
                plan = AnalysisPlan.model_validate_json(h["plan_json"])
                render_answer(get_copilot(ctx).run_plan(plan), f"rp{h['id']}", ctx.store)


def _about() -> None:
    st.markdown(f"""
### SupplyChain Intelligence Copilot — Proof of Concept
**Principe : l'IA comprend, le moteur analytique calcule, l'IA explique.** Aucun chiffre ne provient d'un LLM.

- **Données** : exclusivement synthétiques (aucun lien avec Cailabs). Import CSV/Excel contrôlé en taille et en format.
- **Moteur** : KPI documentés, scores explicables (lissage selon n), anomalies (règles, IQR, z-score, Isolation Forest si n ≥ 300).
- **IA** : analyseur local à règles par défaut ; LLM optionnel (question + catalogue seulement, sortie validée par schéma).
- **Sécurité** : aucun code ni SQL exécuté depuis une question, injections de prompt neutralisées, secrets hors dépôt.
- **Limites** : POC non validé par l'entreprise ; pondérations = hypothèses ; pas de prédiction ML ; pas d'intégration ERP.
- Version des règles : `{RULES_VERSION}`.
""")
