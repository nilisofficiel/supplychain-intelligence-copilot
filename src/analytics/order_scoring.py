"""Order Risk Score + priorisation opérationnelle (CDC §6.2 et §6.3).

La priorité ne dépend pas uniquement du score : des règles d'urgence/criticité peuvent la relever.
Pondérations configurables dans ``Settings``. Hypothèses POC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LEVEL_ORDER, Settings, risk_level

FACTOR_LABELS = {
    "delay": "Retard constaté",
    "proximity": "Proximité de l'échéance",
    "criticality": "Criticité",
    "supplier": "Risque fournisseur",
    "quantity": "Quantité restante",
    "confirmation": "Absence de confirmation",
}
CRIT_POINTS = {"high": 100.0, "medium": 50.0, "low": 10.0}


def _max_level(a: str, b: str) -> str:
    return a if LEVEL_ORDER[a] >= LEVEL_ORDER[b] else b


def score_orders(df: pd.DataFrame, settings: Settings | None = None,
                 supplier_scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une ligne par commande OUVERTE, triée par priorité puis score."""
    from src.analytics.supplier_scoring import score_suppliers

    s = settings or Settings()
    op = df[df["is_open"] & ~df["is_cancelled"]].copy()
    cols = ["order_id", "supplier_name", "risk_score", "priority", "criticality_label", "lines", "overdue_days",
            "days_to_due", "remaining_qty", "value_remaining", "missing_confirmation", "blocked", "drivers",
            "missing_info", "factors"]
    if op.empty:
        return pd.DataFrame(columns=cols)

    sup = supplier_scores if supplier_scores is not None else score_suppliers(df, s)
    sup_map = dict(zip(sup["supplier_name"], sup["risk_score"], strict=False))
    w = s.order_weights()
    has_crit = df["criticality"].notna().any()

    op["f_delay"] = np.where(op["open_overdue"], np.minimum(op["overdue_days"] / 14.0, 1.0) * 100, 0.0)
    op["f_proximity"] = np.where(op["open_overdue"], 100.0,
                                 np.clip(1 - op["days_to_due"].fillna(999) / 14.0, 0, 1) * 100)
    op["f_criticality"] = op["criticality"].map(CRIT_POINTS).fillna(30.0 if has_crit else 0.0)
    op["f_supplier"] = op["supplier_name"].map(sup_map).fillna(0.0)
    op["f_quantity"] = np.where(op["qty_ordered"] > 0, op["remaining_qty"] / op["qty_ordered"] * 100, 0.0)
    op["f_confirmation"] = np.where(op["missing_confirmation"], 100.0, 0.0)
    op["line_score"] = sum(op[f"f_{k}"] * w[k] for k in w)

    rows = []
    for oid, g in op.groupby("order_id", sort=False):
        top = g.loc[g["line_score"].idxmax()]
        factors = {k: float(top[f"f_{k}"]) for k in w}
        contrib = {k: factors[k] * w[k] for k in w}
        score = float(top["line_score"])
        base_level = risk_level(score)
        level = base_level
        overdue = bool(g["open_overdue"].any())
        crit = top["criticality"] if isinstance(top["criticality"], str) else None
        unconfirmed = bool(g["missing_confirmation"].any())
        days_to_due = float(g["days_to_due"].min()) if g["days_to_due"].notna().any() else np.nan
        reasons = []
        if overdue and crit == "high":
            level = _max_level(level, "critique")
            reasons.append("commande critique en retard")
        if overdue and unconfirmed:
            level = _max_level(level, "élevé")
        if (not overdue) and unconfirmed and days_to_due <= 2:
            level = _max_level(level, "élevé")
            reasons.append("échéance ≤ 2 j sans confirmation")
        if bool(g["blocked"].any()):
            level = _max_level(level, "élevé")
            reasons.append("commande bloquée")
        top3 = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:3]
        drivers = "; ".join(f"{FACTOR_LABELS[k]} (+{v:.0f})" for k, v in top3 if v >= 1)
        if reasons:
            drivers = (drivers + " | " if drivers else "") + "règle : " + ", ".join(reasons)
        missing = []
        if not has_crit:
            missing.append("criticité")
        if not bool(g["confirmation_known"].iloc[0]):
            missing.append("confirmation")
        if not g["unit_price"].notna().any():
            missing.append("prix (impact financier)")
        rows.append({
            "order_id": oid,
            "supplier_name": top["supplier_name"],
            "risk_score": round(score, 1),
            "priority": level,
            "criticality_label": top["criticality_label"],
            "lines": len(g),
            "overdue_days": float(g["overdue_days"].max()) if overdue else 0.0,
            "days_to_due": days_to_due,
            "remaining_qty": float(g["remaining_qty"].sum()),
            "value_remaining": float(g["value_remaining"].sum()) if g["unit_price"].notna().any() else np.nan,
            "missing_confirmation": unconfirmed,
            "blocked": bool(g["blocked"].any()),
            "promised_date": g["promised_date"].min(),
            "drivers": drivers or "Aucun facteur marquant",
            "missing_info": ", ".join(missing),
            "factors": factors,
        })
    out = pd.DataFrame(rows)
    out["_lvl"] = out["priority"].map(LEVEL_ORDER)
    out = out.sort_values(["_lvl", "risk_score"], ascending=[False, False]).drop(columns="_lvl").reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out
