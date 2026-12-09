"""Générateur de données SYNTHÉTIQUES (aucune donnée réelle, aucun lien avec Cailabs).

Déterministe (graine fixe) : mêmes paramètres -> mêmes fichiers. Les scénarios
(dégradation d'un fournisseur, fournisseur à historique minimal, anomalies) sont
injectés volontairement pour que la démonstration soit parlante.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_DATE = date(2026, 12, 1)

# nom, pays, catégorie, fiabilité de base (proba de retard), retard moyen (j), tendance
SUPPLIERS = [
    ("Optique Lumière SAS", "France", "Optique", 0.10, 2.0, "stable"),
    ("PhotonTech GmbH", "Allemagne", "Optique", 0.15, 3.0, "stable"),
    ("Laser Parts Ltd", "Royaume-Uni", "Composants laser", 0.45, 6.0, "stable"),
    ("Verre & Précision", "France", "Optique", 0.12, 2.5, "stable"),
    ("MécaUsinage Rhône", "France", "Mécanique", 0.28, 4.0, "stable"),
    ("AlpesMétal", "France", "Mécanique", 0.35, 5.0, "degrade"),
    ("Nordic Components AB", "Suède", "Électronique", 0.18, 3.0, "stable"),
    ("ElectroSud", "Espagne", "Électronique", 0.22, 4.0, "degrade_soudain"),
    ("Taiwan Optics Co", "Taïwan", "Optique", 0.40, 9.0, "stable"),
    ("Cryo Systems Inc", "États-Unis", "Composants laser", 0.30, 7.0, "stable"),
    ("Fibre Pro", "France", "Fibres", 0.08, 1.5, "stable"),
    ("Lyon Câblage", "France", "Électronique", 0.20, 3.0, "stable"),
    ("Swiss Motion AG", "Suisse", "Mécanique", 0.14, 2.0, "stable"),
    ("Poly Plast", "Italie", "Consommables", 0.33, 5.0, "stable"),
    ("EmballagePlus", "France", "Consommables", 0.25, 2.0, "stable"),
    ("Micro Moteurs SA", "France", "Mécanique", 0.18, 3.5, "stable"),
    ("Sensor Valley", "Pays-Bas", "Électronique", 0.16, 3.0, "stable"),
    ("Coatings Expert", "France", "Traitements optiques", 0.50, 10.0, "stable"),
    ("QuartzLab", "Allemagne", "Optique", 0.11, 2.0, "stable"),
    ("Visserie Express", "France", "Consommables", 0.05, 1.0, "stable"),
    ("NanoFab Corp", "Japon", "Composants laser", 0.38, 8.0, "amelioration"),
    ("Isère Usinage", "France", "Mécanique", 0.24, 4.0, "stable"),
    ("AeroFibre", "France", "Fibres", 0.13, 2.5, "stable"),
    ("Cobalt Supplies", "Belgique", "Consommables", 0.21, 3.0, "stable"),
    ("Startup Photonix", "France", "Optique", 0.60, 12.0, "peu_historique"),  # 2 commandes seulement
]

DELAY_REASONS = ["Capacité de production", "Rupture matière première", "Retard transport",
                 "Problème qualité (reprise)", "Retard de confirmation", "Non renseigné"]


def generate(seed: int = 42, n_orders: int = 640, reference: date = REFERENCE_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start = reference - timedelta(days=540)
    names = [s[0] for s in SUPPLIERS]
    weights = np.array([1.0] * len(SUPPLIERS))
    weights[names.index("Startup Photonix")] = 0.0  # géré à part
    weights[names.index("Fibre Pro")] = 3.0
    weights[names.index("Laser Parts Ltd")] = 2.5
    weights[names.index("AlpesMétal")] = 2.5
    weights[names.index("ElectroSud")] = 2.5
    weights[names.index("Visserie Express")] = 2.0
    weights = weights / weights.sum()

    rows: list[dict] = []
    order_num = 24000
    ref_ts = pd.Timestamp(reference)

    def make_order(supplier_idx: int, order_date: date, forced_open: bool = False) -> list[dict]:
        nonlocal order_num
        name, country, cat, p_late, mean_delay, trend = SUPPLIERS[supplier_idx]
        order_num += 1
        oid = f"PO-{order_num}"
        n_lines = int(rng.choice([1, 1, 2, 3], p=[0.45, 0.2, 0.2, 0.15]))
        crit = str(rng.choice(["A", "B", "C"], p=[0.15, 0.35, 0.5]))
        lead = int(max(5, rng.normal(25 if country == "France" else 40, 8)))
        age_days = (reference - order_date).days
        days_from_start = (order_date - start).days
        p = p_late
        md = mean_delay
        if trend == "degrade":  # dégradation progressive
            p = min(0.85, p_late * (0.5 + days_from_start / 540 * 1.6))
            md = mean_delay * (0.6 + days_from_start / 540 * 1.2)
        elif trend == "degrade_soudain" and age_days < 100:
            p, md = 0.85, mean_delay * 2.6
        elif trend == "amelioration":
            p = max(0.05, p_late * (1.4 - days_from_start / 540 * 1.2))
        out: list[dict] = []
        promised = order_date + timedelta(days=lead)
        confirmed_delay = int(rng.integers(0, 6))
        for ln in range(1, n_lines + 1):
            qty = float(max(1, round(rng.lognormal(3.2, 1.0))))
            price = float(round(rng.lognormal(3.5, 0.8), 2))
            is_late = rng.random() < p
            delay = int(max(1, round(rng.exponential(md)))) if is_late else int(rng.integers(-3, 1))
            actual = promised + timedelta(days=delay)
            status = "closed"
            qty_recv: float | None = qty
            actual_d: date | None = actual
            confirmation: date | None = order_date + timedelta(days=confirmed_delay)
            if rng.random() < 0.06 and age_days < 80:
                confirmation = None
            reason = None
            attribution = "Fournisseur"
            if is_late:
                reason = str(rng.choice(DELAY_REASONS, p=[0.28, 0.2, 0.17, 0.1, 0.1, 0.15]))
                if reason == "Retard transport" and rng.random() < 0.5:
                    attribution = "Transporteur"
            if rng.random() < 0.07:
                qty_recv = float(max(1, round(qty * rng.uniform(0.5, 0.95))))
            if rng.random() < 0.01:
                qty_recv = float(round(qty * 1.4))
            still_open = forced_open or actual > ref_ts.date()
            if still_open:
                status, actual_d, qty_recv = "open", None, None
                reason = None
                if rng.random() < 0.22:
                    confirmation = None
                if rng.random() < 0.08 and promised < reference:
                    qty_recv = float(round(qty * rng.uniform(0.3, 0.7)))  # livraison partielle déjà reçue
                    actual_d = promised + timedelta(days=int(rng.integers(0, 5)))
            if rng.random() < 0.03:
                status, actual_d, qty_recv, reason = "cancelled", None, None, None
            out.append({
                "order_id": oid, "line_id": ln, "supplier_id": f"S{names.index(name) + 1:03d}",
                "supplier_name": name, "country": country, "category": cat,
                "order_date": order_date.isoformat(), "promised_date": promised.isoformat(),
                "confirmation_date": confirmation.isoformat() if confirmation else "",
                "actual_delivery_date": actual_d.isoformat() if actual_d else "",
                "qty_ordered": qty, "qty_received": "" if qty_recv is None else qty_recv, "unit_price": price,
                "status": status, "criticality": crit, "delay_reason": reason or "",
                "delay_attribution": attribution if reason else "",
                "blocked": bool(status == "open" and rng.random() < 0.05 and promised < reference),
                "reminders_count": int(rng.poisson(1.2)) if (status == "open" and promised < reference) else 0,
            })
        return out

    for _ in range(n_orders):
        sidx = int(rng.choice(len(SUPPLIERS), p=weights))
        od = start + timedelta(days=int(rng.integers(0, 540 - 3)))
        rows.extend(make_order(sidx, od))
    # Fournisseur à historique minimal : 2 commandes, 1 retard
    sp = names.index("Startup Photonix")
    rows.extend(make_order(sp, reference - timedelta(days=120)))
    rows.extend(make_order(sp, reference - timedelta(days=30), forced_open=True))
    # Commandes ouvertes récentes (pipeline) pour tous les fournisseurs
    for sidx in range(len(SUPPLIERS)):
        for _ in range(int(rng.integers(1, 4))):
            rows.extend(make_order(sidx, reference - timedelta(days=int(rng.integers(3, 45))), forced_open=True))

    df = pd.DataFrame(rows)
    # Anomalies volontaires (pour la démonstration de détection)
    i = df.index[df["status"] == "closed"][5]
    df.loc[i, "promised_date"] = (pd.Timestamp(df.loc[i, "order_date"]) - pd.Timedelta(days=3)).date().isoformat()
    old_closed = df.index[(df["status"] == "closed") & (df["promised_date"] < (reference - timedelta(days=150)).isoformat())]
    j = old_closed[17]
    df.loc[j, "actual_delivery_date"] = (pd.Timestamp(df.loc[j, "promised_date"]) + pd.Timedelta(days=95)).date().isoformat()
    # Doublon exact volontaire
    df = pd.concat([df, df.iloc[[40]]], ignore_index=True)
    df = df.sort_values(["order_date", "order_id", "line_id"]).reset_index(drop=True)
    df["criticality"] = df["criticality"].map({"A": "A", "B": "B", "C": "C"})

    suppliers = pd.DataFrame([{"supplier_id": f"S{i + 1:03d}", "supplier_name": s[0], "country": s[1], "category": s[2]}
                              for i, s in enumerate(SUPPLIERS)])
    return df, suppliers


def write(out_dir: str | Path = "data") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orders, suppliers = generate()
    orders.to_csv(out / "synthetic_orders.csv", index=False, encoding="utf-8")
    suppliers.to_csv(out / "synthetic_suppliers.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    write()
    print("Données synthétiques générées dans ./data")
