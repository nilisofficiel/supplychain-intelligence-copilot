"""Paramètres globaux du POC (hypothèses configurables, à valider avec le métier)."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

RULES_VERSION = "poc-1.0.0"

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 Mo
MAX_ROWS = 200_000


class Settings(BaseModel):
    """Paramètres de calcul. Tous documentés dans le catalogue de KPI."""

    as_of: date | None = Field(default=None, description="Date de référence de l'analyse.")
    tolerance_days: int = Field(default=0, ge=0, le=30, description="Tolérance de livraison (jours).")
    due_soon_days: int = Field(default=7, ge=1, le=60, description="Fenêtre « échéance proche ».")
    min_obs: int = Field(default=5, ge=1, le=100, description="Observations minimales pour un KPI fiable.")
    unconfirmed_after_days: int = Field(default=7, ge=1, le=60)
    shrinkage_k: int = Field(default=5, ge=1, le=50, description="Poids du prior pour le score fournisseur.")

    # Pondérations indicatives du Supplier Risk Score (CDC §6.1)
    w_history: float = 0.40
    w_frequency: float = 0.25
    w_open: float = 0.20
    w_confirm: float = 0.15

    # Pondérations configurables de l'Order Risk Score (CDC §6.2)
    ow_delay: float = 0.25
    ow_proximity: float = 0.15
    ow_criticality: float = 0.15
    ow_supplier: float = 0.20
    ow_quantity: float = 0.10
    ow_confirmation: float = 0.15

    def supplier_weights(self) -> dict[str, float]:
        w = {
            "history": self.w_history,
            "frequency": self.w_frequency,
            "open": self.w_open,
            "confirm": self.w_confirm,
        }
        total = sum(w.values()) or 1.0
        return {k: v / total for k, v in w.items()}

    def order_weights(self) -> dict[str, float]:
        w = {
            "delay": self.ow_delay,
            "proximity": self.ow_proximity,
            "criticality": self.ow_criticality,
            "supplier": self.ow_supplier,
            "quantity": self.ow_quantity,
            "confirmation": self.ow_confirmation,
        }
        total = sum(w.values()) or 1.0
        return {k: v / total for k, v in w.items()}


RISK_LEVELS = [(70, "critique"), (50, "élevé"), (30, "modéré"), (0, "faible")]


def risk_level(score: float | None) -> str:
    """Interprétation indicative CDC §6.1 : 0–29 faible, 30–49 modéré, 50–69 élevé, 70–100 critique."""
    if score is None:
        return "indéterminé"
    for threshold, label in RISK_LEVELS:
        if score >= threshold:
            return label
    return "faible"


LEVEL_ORDER = {"indéterminé": -1, "faible": 0, "modéré": 1, "élevé": 2, "critique": 3}


def confidence_level(n_obs: int) -> str:
    if n_obs >= 15:
        return "haute"
    if n_obs >= 5:
        return "moyenne"
    return "faible"
