"""Catalogue de KPI et moteur de calcul DÉTERMINISTE (CDC §4).

Aucun LLM ici : mêmes données + mêmes paramètres = mêmes résultats. Chaque KPI porte sa définition,
sa formule, ses champs requis, ses exclusions et ses limites d'interprétation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel

from src.config import Settings
from src.data.processor import as_of_of, available_fields

DIMENSIONS: dict[str, str] = {
    "supplier_name": "Fournisseur",
    "category": "Catégorie",
    "criticality_label": "Criticité",
    "promised_month": "Mois d'échéance",
    "promised_quarter": "Trimestre d'échéance",
    "country": "Pays",
    "status_label": "Statut",
    "delay_reason": "Motif de retard",
    "qty_bucket": "Tranche de quantité",
}


@dataclass
class KPIValue:
    value: float | None
    n_obs: int
    n_excluded: int = 0
    note: str = ""


class KPIResult(BaseModel):
    kpi_id: str
    name: str
    value: float | None
    raw_value: float | None = None
    unit: str = ""
    n_obs: int = 0
    n_excluded: int = 0
    sufficient: bool = True
    available: bool = True
    note: str = ""

    def display(self) -> str:
        if not self.available:
            return "indisponible"
        if self.value is None:
            return "n/d"
        return fmt_value(self.value, self.unit)


def fmt_value(v: float, unit: str) -> str:
    if unit == "%":
        return f"{v:.1f} %"
    if unit == "j":
        return f"{v:.1f} j"
    if unit == "pts":
        return f"{v:+.1f} pts"
    if unit == "/100":
        return f"{v:.0f}/100"
    if unit == "€":
        return f"{v:,.0f} €".replace(",", " ")
    if unit in ("", "u"):
        return f"{v:,.0f}".replace(",", " ")
    return f"{v:.1f} {unit}"


@dataclass(frozen=True)
class KPIDef:
    id: str
    name: str
    family: str
    definition: str
    formula: str
    fields: tuple[str, ...]
    unit: str
    exclusions: str
    limits: str
    kind: str  # "rate" | "mean" | "count" | "score" | "sum"
    fn: Callable[[pd.DataFrame, Settings], KPIValue] = field(repr=False, compare=False, default=None)  # type: ignore[assignment]
    higher_is_better: bool | None = None
    granularity: str = "line"  # "line" | "order"
    custom: bool = False


# --------------------------------------------------------------------------- helpers

def _excluded(df: pd.DataFrame, used: pd.Series) -> int:
    return int(len(df) - used.sum())


def _evaluable(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["evaluable"]]


def _collapse_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Passe de la ligne à la commande : une commande est en retard si au moins une ligne évaluable l'est."""
    if df.empty:
        return df
    g = df.groupby("order_key", sort=False)
    out = g.first()
    out["evaluable"] = g["evaluable"].any()
    out["is_late"] = g["is_late"].any()
    out["is_on_time"] = out["evaluable"] & ~out["is_late"]
    out["delay_days"] = g["delay_days"].max()
    out["is_complete"] = g["is_complete"].all()
    out["is_partial"] = g["is_partial"].any()
    out["has_actual"] = g["has_actual"].any()
    out["is_open"] = g["is_open"].any()
    out["open_overdue"] = g["open_overdue"].any()
    out["missing_confirmation"] = g["missing_confirmation"].any()
    out["blocked"] = g["blocked"].any()
    out["order_key"] = out.index
    return out.reset_index(drop=True)


def _ratio(num: float, den: float) -> float | None:
    return float(num / den * 100) if den else None


# --------------------------------------------------------------------------- KPI functions

def _otd(df: pd.DataFrame, s: Settings) -> KPIValue:
    ev = _evaluable(df)
    return KPIValue(_ratio(ev["is_on_time"].sum(), len(ev)), len(ev), _excluded(df, df["evaluable"]))


def _late_rate(df: pd.DataFrame, s: Settings) -> KPIValue:
    ev = _evaluable(df)
    return KPIValue(_ratio(ev["is_late"].sum(), len(ev)), len(ev), _excluded(df, df["evaluable"]))


def _late_count(df: pd.DataFrame, s: Settings) -> KPIValue:
    ev = _evaluable(df)
    return KPIValue(float(ev["is_late"].sum()), len(ev), _excluded(df, df["evaluable"]))


def _avg_lead_time(df: pd.DataFrame, s: Settings) -> KPIValue:
    x = df.loc[df["has_actual"] & df["lead_time_days"].notna(), "lead_time_days"]
    return KPIValue(float(x.mean()) if len(x) else None, len(x), len(df) - len(x))


def _avg_delay(df: pd.DataFrame, s: Settings) -> KPIValue:
    late = df[df["is_late"]]
    return KPIValue(float(late["delay_days"].mean()) if len(late) else (0.0 if df["evaluable"].any() else None),
                    len(late), _excluded(df, df["is_late"]))


def _complete_rate(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["has_actual"] & df["qty_received"].notna() & df["supplier_attributable"]]
    return KPIValue(_ratio(base["is_complete"].sum(), len(base)), len(base), len(df) - len(base))


def _partial_rate(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["has_actual"] & df["qty_received"].notna()]
    return KPIValue(_ratio(base["is_partial"].sum(), len(base)), len(base), len(df) - len(base))


def _reliability(df: pd.DataFrame, s: Settings) -> KPIValue:
    """Indice composite documenté : 50 % OTD + 30 % livraison complète + 20 % (1 − retard moyen/14 j)."""
    otd = _otd(df, s)
    if otd.value is None:
        return KPIValue(None, 0, otd.n_excluded)
    comp = _complete_rate(df, s)
    delay = _avg_delay(df, s)
    comp_v = comp.value if comp.value is not None else otd.value  # à défaut, neutralisé sur l'OTD
    delay_term = 1 - min((delay.value or 0.0) / 14.0, 1.0)
    idx = 0.5 * otd.value + 0.3 * comp_v + 0.2 * delay_term * 100
    note = "" if comp.value is not None else "Livraison complète indisponible : composante neutralisée."
    return KPIValue(float(idx), otd.n_obs, otd.n_excluded, note)


def _n_orders(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[~df["is_cancelled"]]
    return KPIValue(float(base["order_key"].nunique()), len(base), len(df) - len(base))


def _open_orders(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["is_open"]]
    return KPIValue(float(base["order_key"].nunique()), len(base), len(df) - len(base))


def _overdue_orders(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["open_overdue"]]
    return KPIValue(float(base["order_key"].nunique()), len(base), len(df) - len(base))


def _due_soon_orders(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["due_soon"]]
    return KPIValue(float(base["order_key"].nunique()), len(base), len(df) - len(base),
                    f"Échéance dans ≤ {s.due_soon_days} jours")


def _unconfirmed(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["missing_confirmation"]]
    return KPIValue(float(base["order_key"].nunique()), len(base), len(df) - len(base))


def _blocked_rate(df: pd.DataFrame, s: Settings) -> KPIValue:
    op = df[df["is_open"]]
    return KPIValue(_ratio(op["blocked"].sum(), len(op)), len(op), len(df) - len(op))


def _overdue_value(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["open_overdue"]]
    if base["unit_price"].notna().sum() == 0:
        return KPIValue(None, len(base), note="Prix unitaires absents : exposition financière non calculable.")
    return KPIValue(float(base["value_remaining"].sum()), len(base), len(df) - len(base),
                    "" if base["unit_price"].notna().all() else "Lignes sans prix ignorées.")


def _remaining_qty(df: pd.DataFrame, s: Settings) -> KPIValue:
    base = df[df["is_open"]]
    return KPIValue(float(base["remaining_qty"].sum()), len(base), len(df) - len(base))


def _supplier_risk(df: pd.DataFrame, s: Settings) -> KPIValue:
    from src.analytics.supplier_scoring import score_group

    sc = score_group(df, s, prior=None)
    return KPIValue(sc["raw_score"], sc["n_obs"], 0, "Score pondéré (hypothèses POC), non probabiliste.")


def _order_risk(df: pd.DataFrame, s: Settings) -> KPIValue:
    from src.analytics.order_scoring import score_orders

    sc = score_orders(df, s)
    if sc.empty:
        return KPIValue(None, 0)
    return KPIValue(float(sc["risk_score"].mean()), len(sc), 0, "Moyenne des scores des commandes ouvertes.")


def _high_risk_orders(df: pd.DataFrame, s: Settings) -> KPIValue:
    from src.analytics.order_scoring import score_orders

    sc = score_orders(df, s)
    n = int(sc["priority"].isin(["élevé", "critique"]).sum()) if not sc.empty else 0
    return KPIValue(float(n), len(sc))


def _at_risk_value(df: pd.DataFrame, s: Settings) -> KPIValue:
    from src.analytics.order_scoring import score_orders

    sc = score_orders(df, s)
    if sc.empty or sc["value_remaining"].notna().sum() == 0:
        return KPIValue(None, len(sc), note="Montants indisponibles.")
    risky = sc[sc["priority"].isin(["élevé", "critique"])]
    return KPIValue(float(risky["value_remaining"].sum()), len(risky))


def _trend(df: pd.DataFrame, s: Settings) -> KPIValue:
    """Écart d'OTD (points) entre les 90 derniers jours et les 90 jours précédents (par date promise)."""
    as_of = as_of_of(df)
    recent = df[(df["promised_date"] > as_of - pd.Timedelta(days=90)) & (df["promised_date"] <= as_of)]
    prev = df[(df["promised_date"] > as_of - pd.Timedelta(days=180)) & (df["promised_date"] <= as_of - pd.Timedelta(days=90))]
    a, b = _otd(recent, s), _otd(prev, s)
    if a.value is None or b.value is None:
        return KPIValue(None, min(a.n_obs, b.n_obs), note="Historique insuffisant sur l'une des deux fenêtres.")
    return KPIValue(a.value - b.value, min(a.n_obs, b.n_obs), note=f"{a.value:.0f}% récent vs {b.value:.0f}% précédent")


def _recurrent_suppliers(df: pd.DataFrame, s: Settings) -> KPIValue:
    as_of = as_of_of(df)
    win = df[df["is_late"] & (df["promised_date"] > as_of - pd.Timedelta(days=90))]
    c = win.groupby("supplier_name").size()
    return KPIValue(float((c >= 3).sum()), int(len(win)), note="Fournisseurs ≥ 3 retards sur 90 jours")


def _avg_confirmation(df: pd.DataFrame, s: Settings) -> KPIValue:
    x = df.loc[df["confirmation_delay_days"].notna() & (df["confirmation_delay_days"] >= 0), "confirmation_delay_days"]
    return KPIValue(float(x.mean()) if len(x) else None, len(x), len(df) - len(x))


def _avg_reminders(df: pd.DataFrame, s: Settings) -> KPIValue:
    x = df.loc[df["is_open"] & df["reminders_count"].notna(), "reminders_count"]
    return KPIValue(float(x.mean()) if len(x) else None, len(x), len(df) - len(x))


def _intervention_rate(df: pd.DataFrame, s: Settings) -> KPIValue:
    op = df[df["is_open"]]
    needs = op["open_overdue"] | op["missing_confirmation"] | op["blocked"]
    return KPIValue(_ratio(needs.sum(), len(op)), len(op), len(df) - len(op),
                    "Ouverte en retard, sans confirmation ou bloquée.")


# --------------------------------------------------------------------------- catalogue

PERF = "Performance fournisseurs"
ORD = "Performance des commandes"
RISK = "Gestion des risques"
EFF = "Efficacité opérationnelle"

_DELIV = ("promised_date", "actual_delivery_date", "status")

CATALOG: dict[str, KPIDef] = {k.id: k for k in [
    KPIDef("otd", "OTD (livraison à l'heure)", PERF,
           "Part des livraisons évaluables reçues à la date promise (± tolérance).",
           "livraisons à l'heure / livraisons évaluables × 100", _DELIV, "%",
           "Commandes annulées ; livraisons non encore échues ; retards non imputables au fournisseur ; "
           "clôturées sans date réelle.",
           "Dépend de la date promise retenue. Afficher n. Au niveau ligne par défaut.", "rate", _otd, True, "order"),
    KPIDef("late_rate", "Taux de retard", PERF,
           "Part des livraisons évaluables tardives (réceptionnées après la date promise, ou ouvertes déjà échues).",
           "livraisons tardives / livraisons évaluables × 100", _DELIV, "%",
           "Mêmes exclusions que l'OTD. Une ligne ouverte échue est comptée en retard (jamais en succès).",
           "Un taux élevé sur peu d'observations n'est pas concluant.", "rate", _late_rate, False, "order"),
    KPIDef("late_count", "Fréquence des retards", PERF,
           "Nombre de livraisons tardives sur la période.", "Σ livraisons tardives", _DELIV, "u",
           "Mêmes exclusions que l'OTD.", "Dépend du volume : comparer aussi au taux.", "count", _late_count, False,
           "order"),
    KPIDef("avg_lead_time", "Délai moyen", PERF,
           "Délai moyen entre commande et réception.", "moyenne(date réception − date commande)",
           ("order_date", "actual_delivery_date"), "j",
           "Lignes sans réception ; délais négatifs (incohérence).",
           "La moyenne masque la distribution (afficher médiane/histogramme).", "mean", _avg_lead_time, False),
    KPIDef("avg_delay", "Retard moyen", PERF,
           "Moyenne des jours de retard, calculée sur les seules livraisons en retard.",
           "moyenne(jours de retard | livraison tardive)", _DELIV, "j",
           "Livraisons à l'heure (retard = 0) non incluses ; mêmes exclusions que l'OTD.",
           "Sensible aux valeurs extrêmes : lire avec la distribution.", "mean", _avg_delay, False),
    KPIDef("complete_rate", "Livraison complète", PERF,
           "Part des lignes réceptionnées dont la quantité reçue ≥ quantité commandée.",
           "livraisons complètes / livraisons réceptionnées × 100",
           ("actual_delivery_date", "qty_received", "qty_ordered"), "%",
           "Lignes sans quantité reçue (inconnues, non supposées complètes) ; retards non imputables exclus.",
           "Les livraisons partielles sont comptées non complètes ; solde éventuel non suivi.", "rate", _complete_rate,
           True),
    KPIDef("partial_rate", "Taux de livraison partielle", ORD,
           "Part des réceptions avec 0 < quantité reçue < quantité commandée.",
           "réceptions partielles / réceptions × 100", ("actual_delivery_date", "qty_received", "qty_ordered"), "%",
           "Lignes sans quantité reçue.", "Une 2e réception éventuelle n'est pas consolidée dans ce POC.", "rate",
           _partial_rate, False),
    KPIDef("reliability_index", "Fiabilité fournisseur (indice composite)", PERF,
           "Indice composite documenté (0–100).",
           "50 % × OTD + 30 % × livraison complète + 20 % × (1 − min(retard moyen/14 j, 1)) × 100", _DELIV, "/100",
           "Mêmes exclusions que l'OTD.", "Pondérations = hypothèses POC à valider avec le métier.", "score",
           _reliability, True),
    KPIDef("n_orders", "Nombre de commandes", ORD, "Commandes distinctes non annulées.", "nombre d'order_id distincts",
           ("order_id",), "u", "Commandes annulées.", "Commande ≠ ligne : voir lignes pour la granularité fine.",
           "count", _n_orders),
    KPIDef("open_orders", "Commandes ouvertes", ORD, "Commandes ayant au moins une ligne ouverte.",
           "order_id distincts avec ligne ouverte", ("order_id", "status"), "u", "Annulées et clôturées.",
           "Une commande partiellement reçue reste ouverte.", "count", _open_orders),
    KPIDef("overdue_orders", "Commandes en retard", ORD, "Commandes ouvertes dont l'échéance (+ tolérance) est dépassée.",
           "order_id ouverts avec date promise + tolérance < date de référence", ("promised_date", "status"), "u",
           "Non échues, annulées, clôturées.", "Retard constaté à la date de référence.", "count", _overdue_orders,
           False),
    KPIDef("due_soon_orders", "Commandes à échéance proche", ORD, "Commandes ouvertes arrivant à échéance sous peu.",
           "order_id ouverts avec 0 ≤ jours avant échéance ≤ seuil", ("promised_date", "status"), "u",
           "Déjà en retard.", "Seuil configurable (7 j par défaut).", "count", _due_soon_orders, False),
    KPIDef("unconfirmed_orders", "Commandes sans confirmation", ORD,
           "Commandes ouvertes sans confirmation fournisseur.",
           "order_id ouverts sans date ni indicateur de confirmation", ("is_confirmed",), "u",
           "Commandes clôturées/annulées.", "Indisponible si aucune information de confirmation n'est fournie.",
           "count", _unconfirmed, False),
    KPIDef("blocked_rate", "Taux de commandes bloquées", ORD, "Part des lignes ouvertes marquées bloquées.",
           "lignes ouvertes bloquées / lignes ouvertes × 100", ("blocked",), "%", "Lignes non ouvertes.",
           "Dépend de la qualité du marquage « bloquée ».", "rate", _blocked_rate, False),
    KPIDef("overdue_value", "Valeur des commandes en retard", ORD,
           "Valeur du solde restant à recevoir des lignes ouvertes en retard.", "Σ (quantité restante × prix unitaire)",
           ("qty_ordered", "unit_price"), "€", "Lignes sans prix.", "Valeur d'achat, pas impact industriel.", "sum",
           _overdue_value, False),
    KPIDef("remaining_qty", "Quantité restant à réceptionner", ORD, "Quantité non reçue des lignes ouvertes.",
           "Σ max(commandée − reçue, 0)", ("qty_ordered",), "u", "Lignes non ouvertes.",
           "Unités hétérogènes entre articles : à lire par fournisseur/catégorie.", "sum", _remaining_qty),
    KPIDef("supplier_risk_score", "Supplier Risk Score", RISK,
           "Score 0–100 : 40 % retards, 25 % fréquence, 20 % commandes ouvertes, 15 % confirmations manquantes.",
           "Σ pondérations × facteurs (0–100)", _DELIV, "/100",
           "Mêmes exclusions que l'OTD. Calibrage : lissage selon le nombre d'observations (par fournisseur).",
           "Hypothèses POC, pas une probabilité statistique.", "score", _supplier_risk, False),
    KPIDef("order_risk_score", "Order Risk Score (moyen)", RISK,
           "Score moyen de risque des commandes ouvertes (retard, échéance, criticité, fournisseur, quantité, confirmation).",
           "moyenne des scores commande", _DELIV, "/100", "Commandes non ouvertes.",
           "Pondérations configurables, hypothèses POC.", "score", _order_risk, False),
    KPIDef("high_risk_orders", "Commandes à risque élevé/critique", RISK,
           "Nombre de commandes ouvertes de priorité élevée ou critique.", "commandes avec priorité ∈ {élevé, critique}",
           _DELIV, "u", "Commandes non ouvertes.", "Dépend des pondérations.", "count", _high_risk_orders, False),
    KPIDef("at_risk_value", "Exposition financière à risque", RISK,
           "Valeur du solde des commandes de priorité élevée/critique.", "Σ solde × prix des commandes à risque",
           ("unit_price",), "€", "Lignes sans prix.", "Valeur d'achat uniquement.", "sum", _at_risk_value, False),
    KPIDef("performance_trend", "Dégradation des performances", RISK,
           "Écart d'OTD entre les 90 derniers jours et les 90 jours précédents.",
           "OTD(90 j récents) − OTD(90 j précédents)", _DELIV, "pts", "Mêmes exclusions que l'OTD.",
           "Nécessite un historique ≥ 180 jours ; sensible aux petits effectifs.", "mean", _trend, True),
    KPIDef("recurrent_delay_suppliers", "Retards récurrents (fournisseurs)", RISK,
           "Nombre de fournisseurs avec au moins 3 retards sur 90 jours.", "fournisseurs avec ≥ 3 lignes tardives / 90 j",
           _DELIV, "u", "Mêmes exclusions que l'OTD.", "Seuil de 3 = hypothèse POC.", "count", _recurrent_suppliers,
           False),
    KPIDef("avg_confirmation_days", "Temps moyen de confirmation", EFF,
           "Délai moyen entre commande et confirmation fournisseur.", "moyenne(confirmation − commande)",
           ("confirmation_date", "order_date"), "j", "Lignes sans date de confirmation.",
           "Indisponible sans date de confirmation.", "mean", _avg_confirmation, False),
    KPIDef("avg_reminders", "Nombre moyen de relances", EFF, "Relances moyennes sur les lignes ouvertes.",
           "moyenne(reminders_count | ouverte)", ("reminders_count",), "rel.", "Lignes non ouvertes.",
           "Indisponible sans suivi des relances.", "mean", _avg_reminders, False),
    KPIDef("intervention_rate", "Taux de commandes nécessitant une intervention", EFF,
           "Part des lignes ouvertes en retard, sans confirmation ou bloquées.",
           "lignes ouvertes à intervenir / lignes ouvertes × 100", _DELIV, "%", "Lignes non ouvertes.",
           "Mesure la charge de relance, pas la gravité.", "rate", _intervention_rate, False),
]}

# Taux de recommandations suivies : calculé depuis le suivi d'actions (src/storage.py), pas depuis les commandes.


def get_kpi(kpi_id: str) -> KPIDef:
    return CATALOG[kpi_id]


def register_kpi(defn: KPIDef) -> None:
    """Ajoute un KPI validé (humain) au catalogue — jamais automatiquement."""
    CATALOG[defn.id] = defn


def missing_fields(df: pd.DataFrame, kpi: KPIDef) -> list[str]:
    avail = available_fields(df)
    return [f for f in kpi.fields if f not in avail]


def _apply_granularity(df: pd.DataFrame, kpi: KPIDef, granularity: str) -> pd.DataFrame:
    if granularity == "order" and kpi.granularity == "order":
        return _collapse_orders(df)
    return df


def compute_kpi(df: pd.DataFrame, kpi_id: str, settings: Settings | None = None,
                granularity: str = "line", source_df: pd.DataFrame | None = None) -> KPIResult:
    s = settings or Settings()
    kpi = CATALOG[kpi_id]
    probe = source_df if source_df is not None else df
    miss = missing_fields(probe, kpi) if len(probe) else list(kpi.fields)
    if miss and len(probe):
        return KPIResult(kpi_id=kpi_id, name=kpi.name, value=None, unit=kpi.unit, available=False,
                         sufficient=False, note=f"Champs manquants : {', '.join(miss)}")
    if df.empty:
        return KPIResult(kpi_id=kpi_id, name=kpi.name, value=None, unit=kpi.unit, sufficient=False,
                         note="Aucune donnée sur le périmètre sélectionné.")
    res = kpi.fn(_apply_granularity(df, kpi, granularity), s)
    value, note, sufficient = res.value, res.note, True
    if kpi.kind in ("rate", "mean", "score") and res.value is not None and res.n_obs < s.min_obs:
        sufficient = False
        note = (note + " " if note else "") + f"Données insuffisantes (n={res.n_obs} < {s.min_obs}) : calcul non fiable."
        value = None
    if res.value is None and not note:
        note = "Non calculable sur ce périmètre."
        sufficient = False
    return KPIResult(kpi_id=kpi_id, name=kpi.name, value=value, raw_value=res.value, unit=kpi.unit, n_obs=res.n_obs,
                     n_excluded=res.n_excluded, sufficient=sufficient, note=note.strip())


def compute_by(df: pd.DataFrame, kpi_id: str, dim: str, settings: Settings | None = None,
               granularity: str = "line", min_orders: int | None = None) -> pd.DataFrame:
    """KPI ventilé par dimension. Colonnes : dim, value, raw_value, n_obs, n_excluded, sufficient, n_orders."""
    s = settings or Settings()
    if dim not in df.columns:
        raise KeyError(f"Dimension inconnue : {dim}")
    if kpi_id == "supplier_risk_score" and dim == "supplier_name":
        from src.analytics.supplier_scoring import score_suppliers

        sc = score_suppliers(df, s)
        out = pd.DataFrame({dim: sc["supplier_name"], "value": sc["risk_score"], "raw_value": sc["raw_score"],
                            "n_obs": sc["n_obs"], "n_excluded": 0, "sufficient": sc["n_obs"] >= s.min_obs})
        out["n_orders"] = out[dim].map(df.groupby("supplier_name")["order_key"].nunique())
        return out.reset_index(drop=True)
    rows = []
    for key, g in df.groupby(dim, dropna=False, sort=True, observed=True):
        r = compute_kpi(g, kpi_id, s, granularity, source_df=df)
        rows.append({dim: ("Non renseigné" if pd.isna(key) else key), "value": r.value, "raw_value": r.raw_value,
                     "n_obs": r.n_obs, "n_excluded": r.n_excluded, "sufficient": r.sufficient,
                     "n_orders": int(g["order_key"].nunique())})
    out = pd.DataFrame(rows, columns=[dim, "value", "raw_value", "n_obs", "n_excluded", "sufficient", "n_orders"])
    if min_orders:
        out = out[out["n_orders"] >= min_orders]
    return out.reset_index(drop=True)


def compute_many(df: pd.DataFrame, kpi_ids: list[str], settings: Settings | None = None,
                 granularity: str = "line") -> list[KPIResult]:
    return [compute_kpi(df, k, settings, granularity) for k in kpi_ids]


def catalog_table(family: str | None = None) -> pd.DataFrame:
    rows = [{"id": k.id, "KPI": k.name, "Famille": k.family, "Définition": k.definition, "Formule": k.formula,
             "Champs requis": ", ".join(k.fields), "Unité": k.unit, "Exclusions": k.exclusions, "Limites": k.limits,
             "Source": "ajouté (validé)" if k.custom else "catalogue"} for k in CATALOG.values()
            if family in (None, k.family)]
    return pd.DataFrame(rows)


