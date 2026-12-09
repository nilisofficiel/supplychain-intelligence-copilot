"""Détection d'anomalies explicable : règles métier, IQR, z-score, séries temporelles, Isolation Forest (si volume suffisant).

Chaque signal est un *signal de revue*, pas un verdict : il porte sa méthode et ses éléments justificatifs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.kpi_engine import _otd
from src.config import Settings
from src.data.processor import as_of_of

COLUMNS = ["type", "severity", "entity_type", "entity", "date", "detail", "evidence", "method"]
SEV_ORDER = {"élevé": 0, "modéré": 1, "faible": 2}
TYPE_LABELS = {
    "DATE_INCOHERENTE": "Dates incohérentes",
    "SANS_CONFIRMATION": "Commande sans confirmation",
    "ECART_QUANTITE": "Écart quantité commandée / reçue",
    "DELAI_EXTREME": "Délai de livraison extrême",
    "RETARD_EXTREME": "Retard extrême pour ce fournisseur",
    "RETARDS_REPETITIFS": "Retards répétitifs",
    "DEGRADATION": "Dégradation soudaine des performances",
    "DERIVE_DELAIS": "Augmentation inhabituelle des délais",
    "VOLUME_INHABITUEL": "Changement inhabituel de volume de commandes",
    "VALEUR_EXTREME": "Valeur de ligne extrême",
    "MULTIVARIE": "Combinaison inhabituelle (Isolation Forest)",
}


def _row(type_: str, sev: str, etype: str, entity: str, date, detail: str, evidence: str, method: str) -> dict:
    return {"type": type_, "severity": sev, "entity_type": etype, "entity": entity, "date": date,
            "detail": detail, "evidence": evidence, "method": method}


def iqr_bounds(x: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def detect_anomalies(df: pd.DataFrame, settings: Settings | None = None, use_ml: bool = True) -> pd.DataFrame:
    s = settings or Settings()
    as_of = as_of_of(df)
    d = df[~df["is_cancelled"]]
    out: list[dict] = []

    # 1. Dates incohérentes (règle métier)
    bad = d[(d["promised_date"] < d["order_date"]) | (d["has_actual"] & (d["actual_delivery_date"] < d["order_date"]))]
    for _, r in bad.iterrows():
        what = "promise avant commande" if r["promised_date"] < r["order_date"] else "réception avant commande"
        out.append(_row("DATE_INCOHERENTE", "élevé", "commande", r["order_id"], r["order_date"],
                        f"{r['supplier_name']} : {what}.",
                        f"commande {r['order_date']:%Y-%m-%d}, promise {r['promised_date']:%Y-%m-%d}",
                        "Règle métier"))

    # 2. Commandes sans confirmation (règle métier)
    nc = d[d["missing_confirmation"] & (d["age_days"] >= s.unconfirmed_after_days)]
    for oid, g in nc.groupby("order_id"):
        r = g.iloc[0]
        urgent = bool(g["open_overdue"].any() or g["due_soon"].any())
        out.append(_row("SANS_CONFIRMATION", "élevé" if urgent else "modéré", "commande", oid, r["order_date"],
                        f"{r['supplier_name']} : aucune confirmation {int(g['age_days'].max())} j après la commande.",
                        f"échéance {g['promised_date'].min():%Y-%m-%d}", "Règle métier"))

    # 3. Écarts de quantité (règle métier, seuil 10 %)
    gap = d[d["qty_gap_pct"].abs() >= 10]
    for _, r in gap.iterrows():
        g = float(r["qty_gap_pct"])
        out.append(_row("ECART_QUANTITE", "élevé" if abs(g) >= 40 else "modéré", "commande", r["order_id"],
                        r["actual_delivery_date"],
                        f"{r['supplier_name']} : {'sous-livraison' if g < 0 else 'sur-livraison'} de {abs(g):.0f} %.",
                        f"commandé {r['qty_ordered']:.0f}, reçu {r['qty_received']:.0f}", "Règle métier (écart ≥ 10 %)"))

    # 4. Délai extrême (IQR, k=3) — par catégorie si volume suffisant, sinon global
    lt = d[d["lead_time_days"].notna()]
    if len(lt) >= 20:
        for cat, g in lt.groupby(lt["category"].fillna("Autres").astype(str)):
            ref = g if len(g) >= 20 else lt
            lo, hi = iqr_bounds(ref["lead_time_days"], 3.0)
            for _, r in g[g["lead_time_days"] > hi].iterrows():
                out.append(_row("DELAI_EXTREME", "modéré", "commande", r["order_id"], r["actual_delivery_date"],
                                f"{r['supplier_name']} : délai de {r['lead_time_days']:.0f} j (seuil IQR {hi:.0f} j).",
                                f"catégorie {cat}, n={len(ref)}", "IQR (k=3)"))

    # 5. Retard extrême par fournisseur (z-score, n >= 15)
    ev = d[d["evaluable"]]
    for name, g in ev.groupby("supplier_name"):
        if len(g) >= 15 and g["delay_days"].std() > 0:
            z = (g["delay_days"] - g["delay_days"].mean()) / g["delay_days"].std()
            for _, r in g[z > 3].iterrows():
                out.append(_row("RETARD_EXTREME", "modéré", "commande", r["order_id"], r["promised_date"],
                                f"{name} : retard de {r['delay_days']:.0f} j (z = {z[r.name]:.1f}).",
                                f"moyenne fournisseur {g['delay_days'].mean():.1f} j, n={len(g)}", "Z-score (> 3)"))

    # 6-8. Séries temporelles par fournisseur
    w90 = pd.Timedelta(days=90)
    for name, g in d.groupby("supplier_name"):
        rec = g[(g["promised_date"] > as_of - w90) & (g["promised_date"] <= as_of)]
        prv = g[(g["promised_date"] > as_of - 2 * w90) & (g["promised_date"] <= as_of - w90)]
        n_late = int(rec["is_late"].sum())
        rec_ev = int(rec["evaluable"].sum())
        if n_late >= 3 and rec_ev and n_late / rec_ev >= 0.4:
            out.append(_row("RETARDS_REPETITIFS", "élevé" if n_late >= 6 else "modéré", "fournisseur", name, as_of,
                            f"{n_late} retards sur 90 jours ({n_late / rec_ev:.0%} des livraisons évaluables).",
                            f"n={rec_ev}", "Règle métier (≥ 3 retards, ≥ 40 %)"))
        a, b = _otd(rec, s), _otd(prv, s)
        if a.value is not None and b.value is not None and a.n_obs >= 5 and b.n_obs >= 5 and (b.value - a.value) >= 25:
            drop = b.value - a.value
            out.append(_row("DEGRADATION", "élevé" if drop >= 40 else "modéré", "fournisseur", name, as_of,
                            f"OTD en baisse de {drop:.0f} pts sur 90 jours.",
                            f"{a.value:.0f}% (n={a.n_obs}) vs {b.value:.0f}% (n={b.n_obs})",
                            "Série temporelle (fenêtres 90 j)"))
        gl = g[g["lead_time_days"].notna()]
        r_l = gl[(gl["actual_delivery_date"] > as_of - w90) & (gl["actual_delivery_date"] <= as_of)]["lead_time_days"]
        p_l = gl[(gl["actual_delivery_date"] > as_of - 2 * w90) & (gl["actual_delivery_date"] <= as_of - w90)]["lead_time_days"]
        if len(r_l) >= 5 and len(p_l) >= 5:
            inc = r_l.mean() - p_l.mean()
            if inc >= 4 and inc / max(p_l.mean(), 1) >= 0.3:
                out.append(_row("DERIVE_DELAIS", "modéré", "fournisseur", name, as_of,
                                f"Délai moyen +{inc:.0f} j ({inc / p_l.mean():+.0%}) sur 90 jours.",
                                f"{r_l.mean():.0f} j (n={len(r_l)}) vs {p_l.mean():.0f} j (n={len(p_l)})",
                                "Série temporelle (fenêtres 90 j)"))

    # 9. Volumes de commandes inhabituels (z-score mensuel, global)
    cur_month = as_of.to_period("M")
    monthly = d.groupby("order_month")["order_key"].nunique()
    monthly.index = pd.PeriodIndex(monthly.index, freq="M")
    prior_idx = [cur_month - i for i in range(2, 8)]
    hist = monthly.reindex(prior_idx).dropna()
    last_full = monthly.get(cur_month - 1)
    if last_full is not None and len(hist) >= 4 and hist.std() > 0:
        z = (last_full - hist.mean()) / hist.std()
        if abs(z) >= 2.5 and abs(last_full - hist.mean()) >= 3:
            out.append(_row("VOLUME_INHABITUEL", "modéré", "portefeuille", "Toutes commandes", as_of,
                            f"Volume du mois dernier : {last_full} commandes (moyenne {hist.mean():.0f}, z = {z:+.1f}).",
                            f"{len(hist)} mois de référence", "Z-score mensuel (|z| ≥ 2,5)"))

    # 10. Valeurs de ligne extrêmes (IQR sur log, k=3)
    lv = d[d["line_value"].notna() & (d["line_value"] > 0)]
    if len(lv) >= 20:
        logv = np.log(lv["line_value"])
        lo, hi = iqr_bounds(logv, 3.0)
        for idx in logv[(logv > hi) | (logv < lo)].index:
            r = d.loc[idx]
            out.append(_row("VALEUR_EXTREME", "faible", "commande", r["order_id"], r["order_date"],
                            f"{r['supplier_name']} : valeur de ligne {r['line_value']:,.0f} € atypique.".replace(",", " "),
                            f"qté {r['qty_ordered']:.0f} × {r['unit_price']:.2f} €", "IQR sur log(valeur), k=3"))

    # 11. Isolation Forest — uniquement si les données le justifient (n >= 300 réceptions)
    base = pd.DataFrame(out, columns=COLUMNS)
    feats = d[d["has_actual"] & d["lead_time_days"].notna() & d["line_value"].notna()].copy()
    if use_ml and len(feats) >= 300:
        try:
            from sklearn.ensemble import IsolationForest

            X = pd.DataFrame({
                "lead": feats["lead_time_days"], "delay": feats["delay_days"].fillna(0),
                "gap": feats["qty_gap_pct"].abs().fillna(0), "val": np.log1p(feats["line_value"]),
            })
            model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
            pred = model.fit_predict(X)
            scores = -model.score_samples(X)
            flagged = feats.index[pred == -1]
            seen = set(base.loc[base["entity_type"] == "commande", "entity"])
            for idx in sorted(flagged, key=lambda i: -scores[feats.index.get_loc(i)])[:12]:
                r = feats.loc[idx]
                if r["order_id"] in seen:
                    continue
                out.append(_row("MULTIVARIE", "faible", "commande", r["order_id"], r["actual_delivery_date"],
                                f"{r['supplier_name']} : combinaison atypique délai/retard/quantité/valeur.",
                                f"délai {r['lead_time_days']:.0f} j, retard {r['delay_days']:.0f} j, "
                                f"score {scores[feats.index.get_loc(idx)]:.2f}",
                                f"Isolation Forest (n={len(feats)}, graine fixe)"))
        except Exception:  # sklearn indisponible : on se limite aux règles
            pass

    res = pd.DataFrame(out, columns=COLUMNS)
    if res.empty:
        return res
    res["type_label"] = res["type"].map(TYPE_LABELS)
    res["_o"] = res["severity"].map(SEV_ORDER)
    return res.sort_values(["_o", "type", "date"], ascending=[True, True, False]).drop(columns="_o").reset_index(drop=True)
