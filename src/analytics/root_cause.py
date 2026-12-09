"""Analyse des causes racines (CDC §7.1) : associations observées, JAMAIS des causes confirmées."""

from __future__ import annotations

import math

import pandas as pd

from src.config import Settings

DISCLAIMER = ("Association statistique observée dans les données : elle ne prouve pas une cause. "
              "Les motifs de retard sont déclaratifs et non vérifiés.")

DEFAULT_DIMS = {
    "supplier_name": "Fournisseur",
    "category": "Catégorie",
    "country": "Pays",
    "criticality_label": "Criticité",
    "promised_quarter": "Période (trimestre)",
    "qty_bucket": "Tranche de quantité",
    "confirmation_label": "Confirmation fournisseur",
}


def _two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    if min(n1, n2) == 0:
        return 1.0
    p1, p2, p = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    z = abs(p1 - p2) / se
    return float(math.erfc(z / math.sqrt(2)))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion (k succès sur n)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def root_cause_table(df: pd.DataFrame, settings: Settings | None = None,
                     dims: dict[str, str] | None = None) -> pd.DataFrame:
    s = settings or Settings()
    ev = df[df["evaluable"]].copy()
    if ev.empty:
        return pd.DataFrame()
    if "confirmation_known" in ev and bool(ev["confirmation_known"].iloc[0]):
        # Uniquement les lignes réceptionnées : une ligne ouverte non confirmée et échue est en retard par construction.
        lab = ev["is_confirmed"].map({True: "Confirmée", False: "Non confirmée"})
        ev["confirmation_label"] = lab.where(ev["has_actual"])
    glob_late = int(ev["is_late"].sum())
    glob_n = len(ev)
    rows = []
    for dim, label in (dims or DEFAULT_DIMS).items():
        if dim not in ev.columns or ev[dim].isna().all():
            continue
        for level, g in ev.groupby(dim, observed=True):
            n, k = len(g), int(g["is_late"].sum())
            rest_n, rest_k = glob_n - n, glob_late - k
            rate = k / n * 100
            rest_rate = rest_k / rest_n * 100 if rest_n else float("nan")
            p = _two_prop_p(k, n, rest_k, rest_n)
            diff = rate - rest_rate if rest_n else 0.0
            flagged = n >= s.min_obs and p < 0.05 and abs(diff) >= 10
            rows.append({"dimension": label, "niveau": str(level), "n": n, "retards": k,
                         "taux_retard": round(rate, 1), "reste_%": round(rest_rate, 1), "écart_pts": round(diff, 1),
                         "p_value": round(p, 4), "signal": ("sur-représenté" if diff > 0 else "sous-représenté")
                         if flagged else "—"})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_abs"] = out["écart_pts"].abs()
    return out.sort_values(["signal", "_abs"], ascending=[True, False]).drop(columns="_abs") \
        .pipe(lambda x: pd.concat([x[x["signal"] != "—"], x[x["signal"] == "—"]])).reset_index(drop=True)


def delay_reasons(df: pd.DataFrame) -> pd.DataFrame:
    late = df[df["is_late"]]
    if late.empty or late["delay_reason"].isna().all():
        return pd.DataFrame(columns=["motif_déclaré", "retards", "part_%", "retard_moyen_j"])
    g = late.assign(motif=late["delay_reason"].fillna("Non renseigné")).groupby("motif")
    out = g.agg(retards=("is_late", "size"), retard_moyen_j=("delay_days", "mean")).reset_index()
    out["part_%"] = (out["retards"] / out["retards"].sum() * 100).round(1)
    out["retard_moyen_j"] = out["retard_moyen_j"].round(1)
    return out.rename(columns={"motif": "motif_déclaré"}).sort_values("retards", ascending=False).reset_index(drop=True)[
        ["motif_déclaré", "retards", "part_%", "retard_moyen_j"]]
