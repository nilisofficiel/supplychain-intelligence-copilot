"""Simulation « et si un fournisseur livrait N jours plus tard ? » (CDC §7.2)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.analytics.order_scoring import score_orders
from src.analytics.supplier_scoring import score_suppliers
from src.config import LEVEL_ORDER, Settings

LIMITS = ("Simulation sur les seules dates et priorités. Les dépendances de production, les stocks de sécurité et "
          "les coûts d'arrêt ne sont pas disponibles : l'impact industriel ou financier complet n'est pas mesurable.")


@dataclass
class SimulationResult:
    supplier: str
    days: int
    n_lines: int
    n_orders: int
    n_newly_late: int
    exposure_value: float | None
    changes: pd.DataFrame
    limits: list[str] = field(default_factory=lambda: [LIMITS])

    @property
    def n_escalated(self) -> int:
        if self.changes.empty:
            return 0
        return int((self.changes["niveau_après"] > self.changes["niveau_avant"]).sum())


def simulate_supplier_delay(df: pd.DataFrame, supplier: str, days: int,
                            settings: Settings | None = None) -> SimulationResult:
    s = settings or Settings()
    sup_scores = score_suppliers(df, s)
    before = score_orders(df, s, supplier_scores=sup_scores)

    d = df.copy()
    mask = d["is_open"] & (d["supplier_name"] == supplier) & ~d["is_cancelled"]
    newly_late = mask & ~d["open_overdue"]
    d.loc[mask, "open_overdue"] = True
    d.loc[mask, "overdue_days"] = d.loc[mask, "overdue_days"] + days
    d.loc[mask, "is_late"] = True
    after = score_orders(d, s, supplier_scores=sup_scores)

    cols = ["order_id", "supplier_name", "risk_score", "priority"]
    if before.empty:
        changes = pd.DataFrame()
    else:
        m = before[cols].merge(after[cols], on=["order_id", "supplier_name"], suffixes=("_avant", "_après"))
        m = m[m["supplier_name"] == supplier].copy()
        m["delta_score"] = (m["risk_score_après"] - m["risk_score_avant"]).round(1)
        m["niveau_avant"] = m["priority_avant"].map(LEVEL_ORDER)
        m["niveau_après"] = m["priority_après"].map(LEVEL_ORDER)
        changes = m.sort_values("delta_score", ascending=False).reset_index(drop=True)
    exposure = None
    if d.loc[mask, "unit_price"].notna().any():
        exposure = float(d.loc[mask, "value_remaining"].sum())
    return SimulationResult(supplier=supplier, days=days, n_lines=int(mask.sum()),
                            n_orders=int(d.loc[mask, "order_key"].nunique()), n_newly_late=int(newly_late.sum()),
                            exposure_value=exposure, changes=changes)


