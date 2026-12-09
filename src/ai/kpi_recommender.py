"""Recommandation de KPI pertinents « pour CES données » (CDC §5.2).

Aucun LLM : des règles lisent l'état réel du portefeuille (valeurs calculées par le moteur) et proposent les
indicateurs qui méritent d'être suivis, avec une raison chiffrée. Les nouveaux indicateurs (gabarits sûrs) ne sont
proposés qu'à titre de candidats : ils ne sont ajoutés au catalogue qu'après validation humaine.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.ai.kpi_proposals import KPIProposal, propose_kpi
from src.analytics.kpi_engine import CATALOG, compute_kpi
from src.config import Settings


@dataclass
class KPISuggestion:
    name: str
    reason: str
    priority: int  # 1 = très utile, 3 = utile
    kpi_id: str | None = None
    value: str = ""
    proposal: KPIProposal | None = None  # renseigné pour un NOUVEAU KPI (à valider)


_GT, _GE, _LT = operator.gt, operator.ge, operator.lt

# (kpi_id, comparateur, seuil, priorité, gabarit de raison)
_RULES: list[tuple[str, Callable[[float, float], bool], float, int, str]] = [
    ("overdue_orders", _GT, 0, 1, "{v:.0f} commande(s) ouverte(s) ont déjà dépassé leur échéance : à suivre chaque jour."),
    ("high_risk_orders", _GT, 0, 1, "{v:.0f} commande(s) ouverte(s) sont à risque élevé ou critique."),
    ("otd", _LT, 90, 1, "Seulement {v:.0f} % des livraisons évaluables sont à l'heure : l'indicateur de référence à surveiller."),
    ("performance_trend", _LT, -5, 1, "Les performances baissent de {a:.0f} points entre les deux dernières périodes."),
    ("due_soon_orders", _GT, 0, 2, "{v:.0f} commande(s) arrivent à échéance prochainement : anticiper les relances."),
    ("unconfirmed_orders", _GT, 0, 2, "{v:.0f} commande(s) n'ont pas de confirmation du fournisseur."),
    ("overdue_value", _GT, 0, 2, "L'argent immobilisé dans les commandes en retard représente {vf} €."),
    ("avg_delay", _GT, 1, 2, "Quand un fournisseur est en retard, c'est en moyenne de {v:.1f} jour(s)."),
    ("partial_rate", _GT, 8, 2, "{v:.0f} % des livraisons sont partielles : un risque de rupture pour la production."),
    ("blocked_rate", _GT, 0, 2, "{v:.0f} % des commandes sont bloquées : des points de blocage à traiter."),
    ("recurrent_delay_suppliers", _GT, 0, 2, "{v:.0f} fournisseur(s) cumulent des retards répétés sur la période récente."),
    ("intervention_rate", _GE, 15, 3, "{v:.0f} % des commandes demandent une intervention (relance, blocage, retard)."),
    ("avg_confirmation_days", _GT, 3, 3, "Les fournisseurs mettent {v:.1f} jour(s) en moyenne à confirmer."),
]

# nouveaux indicateurs candidats : (question de cadrage, seuil de pertinence, priorité, raison)
_CANDIDATES = [
    ("fournisseurs dont les délais deviennent progressivement moins fiables", 0.3, 2,
     "Le retard moyen évolue de {v:+.2f} jour(s) par mois : repère les fournisseurs qui se dégradent progressivement."),
    ("part des retards graves de plus de 7 jours", 10.0, 2,
     "{v:.0f} % des livraisons évaluables ont plus de 7 jours de retard : mesure la gravité, pas seulement la fréquence."),
]


def recommend_kpis(df: pd.DataFrame, settings: Settings | None = None, exclude: set[str] | None = None,
                   limit: int = 5, with_proposals: bool = True) -> list[KPISuggestion]:
    s = settings or Settings()
    skip = set(exclude or ())
    out: list[KPISuggestion] = []
    if df.empty:
        return out
    for kpi_id, cmp, thr, prio, tpl in _RULES:
        if kpi_id in skip or kpi_id not in CATALOG:
            continue
        res = compute_kpi(df, kpi_id, s, source_df=df)
        if not res.available or res.value is None:
            continue
        v = float(res.value)
        if not cmp(v, thr):
            continue
        out.append(KPISuggestion(name=CATALOG[kpi_id].name, reason=tpl.format(v=v, a=abs(v), vf=f"{v:,.0f}".replace(",", " ")),
                                 priority=prio, kpi_id=kpi_id, value=res.display()))
    if with_proposals:
        for question, thr, prio, phrase in _CANDIDATES:
            p = propose_kpi(question, df, s)
            if p is None or p.id in skip or p.id in CATALOG or p.test_overall is None or p.test_overall < thr:
                continue
            out.append(KPISuggestion(name=p.name, reason=phrase.format(v=p.test_overall), priority=prio,
                                     kpi_id=None, value=f"{p.test_overall:.1f} {p.unit}", proposal=p))
    out.sort(key=lambda x: (x.priority, x.name))
    return out[:limit]
