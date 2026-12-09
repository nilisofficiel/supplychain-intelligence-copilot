"""Moteur de recommandations explicables (CDC §3.8). Règles déterministes ; validation humaine obligatoire."""

from __future__ import annotations

import hashlib
from datetime import datetime

import pandas as pd
from pydantic import BaseModel, Field

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.order_scoring import score_orders
from src.analytics.supplier_scoring import score_suppliers
from src.config import LEVEL_ORDER, Settings, confidence_level

PRIORITY_FROM_SEVERITY = {"élevé": "élevé", "modéré": "modéré", "faible": "faible"}


class Recommendation(BaseModel):
    id: str
    rule: str
    entity_type: str
    entity: str
    problem: str
    evidence: list[str] = Field(default_factory=list)
    priority: str
    factors: list[str] = Field(default_factory=list)
    action: str
    confidence: str
    limits: str
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    status: str = "À examiner"

    def row(self) -> dict:
        return {"priorité": self.priority, "entité": self.entity, "problème": self.problem, "action suggérée": self.action,
                "confiance": self.confidence, "règle": self.rule}


def _rid(rule: str, entity: str, as_of: pd.Timestamp) -> str:
    return hashlib.sha1(f"{rule}|{entity}|{as_of.date()}".encode()).hexdigest()[:10]


def generate_recommendations(df: pd.DataFrame, settings: Settings | None = None, max_items: int = 30,
                             anomalies: pd.DataFrame | None = None) -> list[Recommendation]:
    s = settings or Settings()
    as_of = df.attrs.get("as_of") or df["order_date"].max()
    sup = score_suppliers(df, s)
    orders = score_orders(df, s, supplier_scores=sup)
    anom = anomalies if anomalies is not None else detect_anomalies(df, s)
    recs: list[Recommendation] = []
    sup_n = dict(zip(sup["supplier_name"], sup["n_obs"], strict=False)) if not sup.empty else {}
    sup_score = dict(zip(sup["supplier_name"], sup["risk_score"], strict=False)) if not sup.empty else {}

    # --- Commandes : une seule recommandation par commande (la plus forte)
    for _, o in orders.iterrows():
        if o["priority"] not in ("élevé", "critique"):
            continue
        oid, supplier = o["order_id"], o["supplier_name"]
        crit_high = str(o["criticality_label"]) == "Critique"
        overdue = o["overdue_days"] > 0
        ev = [f"Priorité {o['priority']} (score {o['risk_score']:.0f}/100)",
              f"Échéance : {pd.Timestamp(o['promised_date']):%Y-%m-%d}",
              f"Reste à recevoir : {o['remaining_qty']:.0f}"]
        if overdue:
            ev.append(f"Retard constaté : {o['overdue_days']:.0f} jours")
        if o["missing_confirmation"]:
            ev.append("Aucune confirmation fournisseur")
        factors = [f for f in o["drivers"].split("; ")][:4]
        n = sup_n.get(supplier, 0)
        limits = ("Retard constaté à la date de référence ; la cause n'est pas connue. "
                  f"Fiabilité fournisseur estimée sur n={n} livraisons." + (
                      f" Informations manquantes : {o['missing_info']}." if o["missing_info"] else ""))
        if crit_high and overdue:
            recs.append(Recommendation(
                id=_rid("ESCALADE", oid, as_of), rule="Commande critique à risque", entity_type="commande", entity=oid,
                problem=f"Commande critique {oid} ({supplier}) en retard de {o['overdue_days']:.0f} j.", evidence=ev,
                priority="critique", factors=factors, action="Escalader au responsable achats / production.",
                confidence="haute", limits=limits))
        elif overdue:
            recs.append(Recommendation(
                id=_rid("CONTACT", oid, as_of), rule="Commande en retard", entity_type="commande", entity=oid,
                problem=f"Commande {oid} ({supplier}) en retard de {o['overdue_days']:.0f} j.", evidence=ev,
                priority=o["priority"], factors=factors, action=f"Contacter {supplier} pour obtenir une date de livraison ferme.",
                confidence="haute", limits=limits))
        elif o["missing_confirmation"]:
            recs.append(Recommendation(
                id=_rid("CONFIRM", oid, as_of), rule="Absence de confirmation", entity_type="commande", entity=oid,
                problem=f"Commande {oid} ({supplier}) à échéance proche sans confirmation.", evidence=ev,
                priority=o["priority"], factors=factors, action=f"Demander une confirmation de date à {supplier}.",
                confidence="haute", limits=limits))

    # --- Anomalies fournisseurs / quantités
    if not anom.empty:
        for _, a in anom.iterrows():
            if a["type"] == "RETARDS_REPETITIFS":
                n = sup_n.get(a["entity"], 0)
                recs.append(Recommendation(
                    id=_rid("SUIVI", a["entity"], as_of), rule="Retards répétitifs", entity_type="fournisseur",
                    entity=a["entity"], problem=f"{a['entity']} : {a['detail']}", evidence=[a["evidence"], a["method"],
                                                                                     f"Supplier Risk Score {sup_score.get(a['entity'], 0):.0f}/100"],
                    priority=a["severity"], factors=["Retards sur 90 jours", "Historique du fournisseur"],
                    action="Renforcer le suivi fournisseur (point hebdomadaire, jalons intermédiaires).",
                    confidence=confidence_level(n),
                    limits="Corrélation observée ; la cause (capacité, matière, transport…) reste à confirmer avec le fournisseur."))
            elif a["type"] in ("DEGRADATION", "DERIVE_DELAIS"):
                n = sup_n.get(a["entity"], 0)
                recs.append(Recommendation(
                    id=_rid("CAUSES", a["entity"] + a["type"], as_of), rule="Dégradation des performances",
                    entity_type="fournisseur", entity=a["entity"], problem=f"{a['entity']} : {a['detail']}",
                    evidence=[a["evidence"], a["method"]], priority=a["severity"],
                    factors=["Comparaison de fenêtres 90 jours"], action="Examiner les causes avec le fournisseur et les achats.",
                    confidence=confidence_level(min(n, 15)),
                    limits="Petits effectifs possibles sur chaque fenêtre ; vérifier un éventuel effet saisonnier."))
        gaps = anom[anom["type"] == "ECART_QUANTITE"]
        recent = gaps[pd.to_datetime(gaps["date"]) > as_of - pd.Timedelta(days=120)] if not gaps.empty else gaps
        for sup_name, g in recent.assign(sup=recent["detail"].str.split(" :").str[0]).groupby("sup") if not recent.empty else []:
            if len(g) >= 2 or (g["severity"] == "élevé").any():
                recs.append(Recommendation(
                    id=_rid("RECEPTION", sup_name, as_of), rule="Écart de quantité", entity_type="fournisseur", entity=sup_name,
                    problem=f"{sup_name} : {len(g)} écart(s) de quantité commandée/reçue sur 120 jours.",
                    evidence=g["detail"].head(3).tolist(), priority="élevé" if (g["severity"] == "élevé").any() else "modéré",
                    factors=["Écarts ≥ 10 %"], action="Vérifier les réceptions (bons de livraison, saisie) avant relance.",
                    confidence="moyenne", limits="L'écart peut venir d'une erreur de saisie à la réception plutôt que du fournisseur."))

    seen: set[str] = set()
    uniq = []
    for r in recs:
        if r.id not in seen:
            seen.add(r.id)
            uniq.append(r)
    uniq.sort(key=lambda r: (-LEVEL_ORDER.get(r.priority, 0), r.entity))
    return uniq[:max_items]
