"""Nettoyage / normalisation documentés + enrichissement métier (CDC §3.1 et §4.5).

Aucune correction silencieuse : chaque transformation est consignée dans ``corrections``.
Les données brutes (``LoadResult.raw``) ne sont jamais modifiées.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.config import Settings
from src.data.loader import LoadResult
from src.data.schema import (
    CANONICAL,
    CRITICALITY_SYNONYMS,
    FALSE_VALUES,
    NON_SUPPLIER_ATTRIBUTIONS,
    STATUS_SYNONYMS,
    TRUE_VALUES,
    normalize_header,
)
from src.data.validator import _parse_dates, _to_num


@dataclass
class Correction:
    code: str
    description: str
    count: int = 0
    examples: list[str] = field(default_factory=list)


@dataclass
class ProcessResult:
    df: pd.DataFrame
    corrections: list[Correction]


_STATUS_LOOKUP = {normalize_header(s): k for k, vs in STATUS_SYNONYMS.items() for s in vs}
_CRIT_LOOKUP = {normalize_header(s): k for k, vs in CRITICALITY_SYNONYMS.items() for s in vs}
_TRUE = {normalize_header(v) for v in TRUE_VALUES}
_FALSE = {normalize_header(v) for v in FALSE_VALUES}
_NON_SUPPLIER = {normalize_header(v) for v in NON_SUPPLIER_ATTRIBUTIONS}


def _clean_str(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return out.replace("", pd.NA)


def _bool(s: pd.Series) -> pd.Series:
    def conv(v: object) -> bool:
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return False
        return normalize_header(str(v)) in _TRUE

    return s.map(conv).astype(bool)


def normalize(load: LoadResult) -> ProcessResult:
    """Construit le tableau canonique typé à partir du brut, en journalisant chaque correction."""
    raw, mp = load.raw, load.mapping
    corr: list[Correction] = []
    df = pd.DataFrame(index=raw.index)
    for canon, (typ, _, _) in CANONICAL.items():
        if canon not in mp:
            continue
        src = raw[mp[canon]]
        if typ == "date":
            df[canon] = _parse_dates(src)
        elif typ == "float":
            df[canon] = _to_num(src).astype(float)
        elif typ == "bool":
            df[canon] = _bool(src)
        else:
            df[canon] = _clean_str(src)

    n0 = len(df)
    df["source_row"] = raw.index + 2  # n° de ligne dans le fichier (en-tête = 1)

    # Fournisseur : fallback entre id et nom
    if "supplier_name" not in df and "supplier_id" in df:
        df["supplier_name"] = df["supplier_id"]
        corr.append(Correction("SUPPLIER_NAME_FROM_ID", "Nom fournisseur absent : identifiant utilisé comme nom."))
    if "supplier_id" not in df:
        df["supplier_id"] = df["supplier_name"]
        corr.append(Correction("SUPPLIER_ID_FROM_NAME", "Identifiant fournisseur absent : nom utilisé comme identifiant."))

    # Lignes inexploitables (clés manquantes ou dates illisibles)
    required_ok = df[["order_id", "supplier_name", "order_date", "promised_date", "qty_ordered"]].notna().all(axis=1)
    if (~required_ok).any():
        bad = df.loc[~required_ok]
        corr.append(Correction(
            "ROWS_DROPPED_INCOMPLETE",
            "Lignes écartées des calculs car un champ obligatoire est manquant ou illisible (conservées dans le fichier source).",
            int((~required_ok).sum()), [f"ligne {r}" for r in bad["source_row"].head(5)]))
        df = df.loc[required_ok].copy()
    if (df["qty_ordered"] < 0).any():
        neg = df["qty_ordered"] < 0
        corr.append(Correction("ROWS_DROPPED_NEGATIVE", "Lignes à quantité négative écartées.", int(neg.sum())))
        df = df.loc[~neg].copy()

    # Statut
    if "status" in df:
        norm = df["status"].map(lambda x: normalize_header(x) if isinstance(x, str) else None)
        mapped = norm.map(lambda x: _STATUS_LOOKUP.get(x) if x else None)
        unknown = df["status"].notna() & mapped.isna()
        if unknown.any():
            corr.append(Correction("STATUS_UNKNOWN_TO_OPEN",
                                   "Statuts non reconnus interprétés selon la réception (réception → clôturée, sinon ouverte).",
                                   int(unknown.sum()), df.loc[unknown, "status"].drop_duplicates().head(4).tolist()))
        has_act = df["actual_delivery_date"].notna() if "actual_delivery_date" in df else pd.Series(False, index=df.index)
        inferred = np.where(has_act, "closed", "open")
        df["status"] = mapped.where(mapped.notna(), pd.Series(inferred, index=df.index))
    else:
        has_act = df["actual_delivery_date"].notna() if "actual_delivery_date" in df else pd.Series(False, index=df.index)
        df["status"] = np.where(has_act, "closed", "open")
        corr.append(Correction("STATUS_INFERRED",
                               "Colonne statut absente : statut déduit (réception renseignée → clôturée, sinon ouverte).",
                               len(df)))

    # Criticité
    if "criticality" in df:
        crit = df["criticality"].map(lambda x: _CRIT_LOOKUP.get(normalize_header(x)) if isinstance(x, str) else None)
        unk = df["criticality"].notna() & crit.isna()
        if unk.any():
            corr.append(Correction("CRITICALITY_UNKNOWN", "Criticités non reconnues laissées « non renseignées ».",
                                   int(unk.sum())))
        df["criticality"] = crit

    # Doublons exacts (avant toute génération de n° de ligne)
    dup = df.drop(columns=["source_row"]).duplicated(keep="first")
    if dup.any():
        corr.append(Correction("EXACT_DUPLICATES_REMOVED",
                               "Doublons exacts supprimés (première occurrence conservée).",
                               int(dup.sum()), [f"ligne {r}" for r in df.loc[dup, "source_row"].head(5)]))
        df = df.loc[~dup].copy()

    # Ligne
    if "line_id" not in df:
        df["line_id"] = (df.groupby("order_id").cumcount() + 1).astype(str)
    else:
        df["line_id"] = df["line_id"].fillna("1")
    kdup = df.duplicated(subset=["order_id", "line_id"], keep=False)
    if kdup.any():
        corr.append(Correction("KEY_DUPLICATES_KEPT",
                               "Lignes distinctes partageant la même clé commande/ligne conservées : arbitrage métier requis.",
                               int(kdup.sum()), df.loc[kdup, "order_id"].drop_duplicates().head(4).tolist()))
    df["dup_key"] = kdup

    # Texte normalisé
    for c in ("supplier_name", "category", "country", "delay_reason", "delay_attribution"):
        if c in df:
            df[c] = df[c].astype("string")
    for canon in ("category", "country", "delay_reason", "delay_attribution", "criticality", "confirmation_date",
                  "confirmed", "blocked", "qty_received", "unit_price", "actual_delivery_date", "reminders_count"):
        if canon not in df:
            df[canon] = pd.NA if canon not in ("confirmed", "blocked") else False
    df["confirmation_known"] = ("confirmed" in mp) or ("confirmation_date" in mp)
    df["blocked_known"] = "blocked" in mp
    df["reminders_known"] = "reminders_count" in mp

    if len(df) != n0:
        corr.append(Correction("SUMMARY", f"{n0 - len(df)} ligne(s) écartée(s) sur {n0} avant calcul.", n0 - len(df)))
    df = df.reset_index(drop=True)
    return ProcessResult(df=df, corrections=corr)


def resolve_as_of(df: pd.DataFrame, settings: Settings | None = None) -> pd.Timestamp:
    if settings and settings.as_of:
        return pd.Timestamp(settings.as_of).normalize()
    cands = []
    for c in ("actual_delivery_date", "order_date", "confirmation_date"):
        if c in df and df[c].notna().any():
            cands.append(df[c].max())
    return (max(cands) if cands else pd.Timestamp(date.today())).normalize()


def enrich(df: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Ajoute les colonnes dérivées appliquant les règles de calcul du CDC §4.5."""
    s = settings or Settings()
    as_of = resolve_as_of(df, s)
    d = df.copy()
    tol = pd.Timedelta(days=s.tolerance_days)

    d["actual_delivery_date"] = pd.to_datetime(d["actual_delivery_date"])
    d["confirmation_date"] = pd.to_datetime(d["confirmation_date"])
    d["qty_received"] = pd.to_numeric(d["qty_received"], errors="coerce")
    d["unit_price"] = pd.to_numeric(d["unit_price"], errors="coerce")
    d["reminders_count"] = pd.to_numeric(d["reminders_count"], errors="coerce")
    d["confirmed"] = d["confirmed"].fillna(False).astype(bool)
    d["blocked"] = d["blocked"].fillna(False).astype(bool)

    d["is_cancelled"] = d["status"].eq("cancelled")
    d["is_open"] = d["status"].eq("open")
    d["has_actual"] = d["actual_delivery_date"].notna() & ~d["is_cancelled"]

    attr = d["delay_attribution"].astype("string").map(
        lambda x: normalize_header(x) if isinstance(x, str) else None)
    d["supplier_attributable"] = ~attr.isin(_NON_SUPPLIER)

    d["open_overdue"] = d["is_open"] & ((d["promised_date"] + tol) < as_of)
    d["days_to_due"] = np.where(d["is_open"], (d["promised_date"] - as_of).dt.days, np.nan)
    d["due_soon"] = d["is_open"] & ~d["open_overdue"] & (d["days_to_due"] <= s.due_soon_days)

    # Évaluable : ni annulée, imputable fournisseur, et (réceptionnée OU ouverte déjà échue)
    d["evaluable"] = (~d["is_cancelled"]) & d["supplier_attributable"] & (d["has_actual"] | d["open_overdue"])
    late_delivered = d["has_actual"] & (d["actual_delivery_date"] > d["promised_date"] + tol)
    d["is_late"] = d["evaluable"] & (late_delivered | (~d["has_actual"] & d["open_overdue"]))
    d["is_on_time"] = d["evaluable"] & ~d["is_late"]

    delay_actual = (d["actual_delivery_date"] - d["promised_date"]).dt.days
    delay_open = (as_of - d["promised_date"]).dt.days
    delay = np.where(d["has_actual"], delay_actual, delay_open)
    d["delay_days"] = np.where(d["evaluable"], np.clip(delay, 0, None), np.nan)
    d["overdue_days"] = np.where(d["open_overdue"], np.clip(delay_open, 0, None), 0.0)
    lead = np.where(d["has_actual"], (d["actual_delivery_date"] - d["order_date"]).dt.days, np.nan)
    d["lead_time_days"] = np.where(lead < 0, np.nan, lead)  # délai négatif = incohérence, exclu

    qr = d["qty_received"]
    d["is_complete"] = d["has_actual"] & qr.notna() & (qr >= d["qty_ordered"])
    d["is_partial"] = d["has_actual"] & qr.notna() & (qr > 0) & (qr < d["qty_ordered"])
    d["qty_gap_pct"] = np.where(d["has_actual"] & qr.notna() & (d["qty_ordered"] > 0),
                                (qr - d["qty_ordered"]) / d["qty_ordered"] * 100, np.nan)
    d["remaining_qty"] = np.where(d["is_open"], np.clip(d["qty_ordered"] - qr.fillna(0), 0, None), 0.0)
    d["value_remaining"] = d["remaining_qty"] * d["unit_price"]
    d["line_value"] = d["qty_ordered"] * d["unit_price"]

    d["is_confirmed"] = d["confirmed"] | d["confirmation_date"].notna()
    d["missing_confirmation"] = d["is_open"] & d["confirmation_known"] & ~d["is_confirmed"]
    d["confirmation_delay_days"] = np.where(d["confirmation_date"].notna(),
                                            (d["confirmation_date"] - d["order_date"]).dt.days, np.nan)
    d["age_days"] = (as_of - d["order_date"]).dt.days

    d["promised_month"] = d["promised_date"].dt.to_period("M").astype(str)
    d["promised_quarter"] = d["promised_date"].dt.to_period("Q").astype(str)
    d["order_month"] = d["order_date"].dt.to_period("M").astype(str)
    d["criticality_label"] = d["criticality"].map({"high": "Critique", "medium": "Importante", "low": "Standard"}) \
        .fillna("Non renseignée")
    d["status_label"] = d["status"].map({"open": "Ouverte", "closed": "Clôturée", "cancelled": "Annulée"})
    d["qty_bucket"] = pd.cut(d["qty_ordered"], bins=[-0.01, 10, 100, 1000, np.inf],
                             labels=["≤10", "11–100", "101–1000", ">1000"]).astype("string")
    d["order_key"] = d["order_id"].astype(str)
    d.attrs["as_of"] = as_of
    return d


def available_fields(df: pd.DataFrame) -> set[str]:
    """Champs réellement exploitables (colonne présente et renseignée sur au moins une ligne)."""
    out = {c for c in df.columns if df[c].notna().any()}
    if "confirmation_known" in df and not bool(df["confirmation_known"].iloc[0] if len(df) else False):
        out -= {"confirmed", "confirmation_date", "is_confirmed", "missing_confirmation", "confirmation_delay_days"}
    if "blocked_known" in df and not bool(df["blocked_known"].iloc[0] if len(df) else False):
        out -= {"blocked"}
    if "reminders_known" in df and not bool(df["reminders_known"].iloc[0] if len(df) else False):
        out -= {"reminders_count"}
    if "criticality" in df and df["criticality"].isna().all():
        out -= {"criticality"}
    return out


def as_of_of(df: pd.DataFrame) -> pd.Timestamp:
    a = df.attrs.get("as_of")
    return a if a is not None else resolve_as_of(df)
