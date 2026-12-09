"""Validation et rapport de qualité des données (complétude, unicité, validité, cohérence, fraîcheur)."""

from __future__ import annotations

from datetime import date

import pandas as pd
from pydantic import BaseModel, Field

from src.data.loader import LoadResult
from src.data.schema import CANONICAL, CRITICALITY_SYNONYMS, FALSE_VALUES, STATUS_SYNONYMS, TRUE_VALUES, normalize_header


class Issue(BaseModel):
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    count: int = 0
    examples: list[str] = Field(default_factory=list)


class QualityReport(BaseModel):
    n_rows: int
    n_cols: int
    issues: list[Issue] = Field(default_factory=list)
    completeness: dict[str, float] = Field(default_factory=dict)  # % non vide par colonne canonique
    dimensions: dict[str, float] = Field(default_factory=dict)  # score 0-100 par dimension qualité
    freshness_days: int | None = None
    enrichment: float = 0.0  # % moyen de remplissage des champs optionnels (information, hors score global)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def error_share(self) -> float:
        """Part approximative (borne haute) des lignes touchées par une erreur."""
        if not self.n_rows:
            return 1.0
        return min(1.0, sum(i.count for i in self.errors if i.code != "MISSING_COLUMNS") / self.n_rows)

    @property
    def is_valid(self) -> bool:
        """Fichier exploitable : colonnes obligatoires présentes et au plus 20 % de lignes en erreur.

        Les lignes en erreur sont écartées ou signalées (jamais corrigées silencieusement).
        """
        return not any(i.code == "MISSING_COLUMNS" for i in self.errors) and self.error_share <= 0.20

    @property
    def global_score(self) -> float:
        if not self.dimensions:
            return 0.0
        score = round(sum(self.dimensions.values()) / len(self.dimensions), 1)
        # un jeu qui présente au moins une anomalie ne peut pas afficher 100 %
        return min(score, 99.9) if self.issues else score


def _parse_dates(s: pd.Series) -> pd.Series:
    """ISO d'abord, puis jour/mois (format français)."""
    txt = s.astype("string").str.strip()
    iso = pd.to_datetime(txt, errors="coerce", format="%Y-%m-%d")
    mask = iso.isna() & txt.notna()
    if mask.any():
        fr = pd.to_datetime(txt[mask], errors="coerce", dayfirst=True, format="mixed")
        iso = iso.copy()
        iso[mask] = fr
    return iso


def _to_num(s: pd.Series) -> pd.Series:
    txt = s.astype("string").str.strip().str.replace("\u202f", "", regex=False).str.replace(" ", "", regex=False)
    txt = txt.str.replace(",", ".", regex=False)
    return pd.to_numeric(txt, errors="coerce")


def _examples(series: pd.Series, n: int = 4) -> list[str]:
    return [str(v) for v in series.head(n).tolist()]


def validate(load: LoadResult, today: date | None = None) -> QualityReport:
    """Produit un rapport de qualité sans rien modifier aux données brutes."""
    raw, mp = load.raw, load.mapping
    report = QualityReport(n_rows=len(raw), n_cols=raw.shape[1])

    if load.missing_required:
        labels = ", ".join(f"{c} ({CANONICAL[c][2]})" for c in load.missing_required)
        report.issues.append(Issue(severity="error", code="MISSING_COLUMNS",
                                   message=f"Colonnes obligatoires introuvables : {labels}.",
                                   count=len(load.missing_required)))
        report.dimensions = {"complétude": 0.0}
        return report

    lambda c: raw[mp[c]] if c in mp else None  # noqa: E731

    # Complétude
    for canon in CANONICAL:
        if canon in mp:
            filled = raw[mp[canon]].astype("string").str.strip().replace("", pd.NA).notna().mean() * 100
            report.completeness[canon] = round(float(filled), 1)
    for canon in ("order_id", "supplier_name", "order_date", "promised_date", "qty_ordered"):
        if canon in mp:
            miss = raw[mp[canon]].astype("string").str.strip().replace("", pd.NA).isna()
            if miss.any():
                report.issues.append(Issue(
                    severity="error", code=f"MISSING_{canon.upper()}",
                    message=f"Valeurs manquantes dans la colonne obligatoire « {CANONICAL[canon][2]} ».",
                    count=int(miss.sum()), examples=[f"ligne {i + 2}" for i in raw.index[miss][:4]]))

    # Validité des dates
    parsed: dict[str, pd.Series] = {}
    bad_dates_total = 0
    for canon in [c for c, (t, _, _) in CANONICAL.items() if t == "date" and c in mp]:
        src = raw[mp[canon]]
        p = _parse_dates(src)
        parsed[canon] = p
        bad = p.isna() & src.astype("string").str.strip().replace("", pd.NA).notna()
        if bad.any():
            bad_dates_total += int(bad.sum())
            report.issues.append(Issue(severity="error", code=f"INVALID_DATE_{canon.upper()}",
                                       message=f"Dates illisibles dans « {CANONICAL[canon][2]} ».",
                                       count=int(bad.sum()), examples=_examples(src[bad])))

    # Validité numérique
    bad_nums_total = 0
    nums: dict[str, pd.Series] = {}
    for canon in [c for c, (t, _, _) in CANONICAL.items() if t == "float" and c in mp]:
        src = raw[mp[canon]]
        p = _to_num(src)
        nums[canon] = p
        bad = p.isna() & src.astype("string").str.strip().replace("", pd.NA).notna()
        if bad.any():
            bad_nums_total += int(bad.sum())
            report.issues.append(Issue(severity="error", code=f"INVALID_NUMBER_{canon.upper()}",
                                       message=f"Valeurs non numériques dans « {CANONICAL[canon][2]} ».",
                                       count=int(bad.sum()), examples=_examples(src[bad])))
        neg = p < 0
        if neg.any():
            bad_nums_total += int(neg.sum())
            report.issues.append(Issue(severity="error", code=f"NEGATIVE_{canon.upper()}",
                                       message=f"Valeurs négatives dans « {CANONICAL[canon][2]} ».",
                                       count=int(neg.sum()), examples=_examples(src[neg])))
    if "qty_ordered" in nums and (nums["qty_ordered"] == 0).any():
        z = int((nums["qty_ordered"] == 0).sum())
        report.issues.append(Issue(severity="warning", code="ZERO_QTY", message="Quantités commandées nulles.",
                                   count=z))

    # Unicité
    key_cols = [mp["order_id"]] + ([mp["line_id"]] if "line_id" in mp else [])
    dup_key = raw.duplicated(subset=key_cols, keep="first")
    exact_dup = raw.duplicated(keep="first")
    n_dup = int(dup_key.sum())
    if n_dup:
        report.issues.append(Issue(
            severity="warning", code="DUPLICATES",
            message=(f"{n_dup} ligne(s) en doublon sur la clé commande{'/ligne' if 'line_id' in mp else ''} "
                     f"({int(exact_dup.sum())} doublon(s) exact(s)). Les doublons exacts seront écartés "
                     "avec traçabilité ; les autres doivent être arbitrés."),
            count=n_dup, examples=_examples(raw.loc[dup_key, mp["order_id"]])))
    if "line_id" not in mp and n_dup:
        report.issues.append(Issue(severity="info", code="NO_LINE_ID",
                                   message="Pas de colonne « ligne » : une commande = une ligne (granularité commande)."))

    # Cohérence
    od, pdte = parsed.get("order_date"), parsed.get("promised_date")
    ad = parsed.get("actual_delivery_date")
    incoherent = 0
    if od is not None and pdte is not None:
        bad = (pdte < od).fillna(False)
        if bad.any():
            incoherent += int(bad.sum())
            report.issues.append(Issue(severity="error", code="PROMISED_BEFORE_ORDER",
                                       message="Date promise antérieure à la date de commande.",
                                       count=int(bad.sum()), examples=[f"ligne {i + 2}" for i in raw.index[bad][:4]]))
    if od is not None and ad is not None:
        bad = (ad < od).fillna(False)
        if bad.any():
            incoherent += int(bad.sum())
            report.issues.append(Issue(severity="error", code="DELIVERY_BEFORE_ORDER",
                                       message="Réception antérieure à la commande.",
                                       count=int(bad.sum()), examples=[f"ligne {i + 2}" for i in raw.index[bad][:4]]))
    ref = pd.Timestamp(today or date.today())
    if ad is not None:
        fut = (ad > ref + pd.Timedelta(days=1)).fillna(False)
        if fut.any():
            incoherent += int(fut.sum())
            report.issues.append(Issue(severity="warning", code="FUTURE_DELIVERY",
                                       message="Réceptions datées dans le futur (par rapport à la date de référence).",
                                       count=int(fut.sum())))
    if "qty_received" in nums and "qty_ordered" in nums:
        over = (nums["qty_received"] > nums["qty_ordered"] * 1.5).fillna(False)
        if over.any():
            report.issues.append(Issue(severity="warning", code="OVER_RECEIPT",
                                       message="Quantités reçues supérieures de plus de 50 % à la commande.",
                                       count=int(over.sum())))

    # Valeurs catégorielles inconnues
    if "status" in mp:
        known = {normalize_header(s).replace("_", " ") for v in STATUS_SYNONYMS.values() for s in v}
        norm = raw[mp["status"]].astype("string").str.strip().str.lower().map(
            lambda x: normalize_header(x).replace("_", " ") if isinstance(x, str) else x)
        unk = norm.notna() & ~norm.isin(known) & (norm != "")
        if unk.any():
            report.issues.append(Issue(severity="warning", code="UNKNOWN_STATUS",
                                       message="Statuts non reconnus (traités comme « ouverte » si sans réception).",
                                       count=int(unk.sum()), examples=_examples(raw.loc[unk, mp["status"]].drop_duplicates())))
    if "criticality" in mp:
        known = {normalize_header(s) for v in CRITICALITY_SYNONYMS.values() for s in v}
        norm = raw[mp["criticality"]].astype("string").map(lambda x: normalize_header(x) if isinstance(x, str) else x)
        unk = norm.notna() & ~norm.isin(known) & (norm != "")
        if unk.any():
            report.issues.append(Issue(severity="warning", code="UNKNOWN_CRITICALITY",
                                       message="Niveaux de criticité non reconnus.", count=int(unk.sum()),
                                       examples=_examples(raw.loc[unk, mp["criticality"]].drop_duplicates())))
    for b in ("confirmed", "blocked"):
        if b in mp:
            known = TRUE_VALUES | FALSE_VALUES
            norm = raw[mp[b]].astype("string").str.strip().str.lower().map(
                lambda x: normalize_header(x) if isinstance(x, str) else x)
            unk = norm.notna() & ~norm.isin({normalize_header(k) for k in known})
            if unk.any():
                report.issues.append(Issue(severity="warning", code=f"UNKNOWN_BOOL_{b.upper()}",
                                           message=f"Valeurs booléennes non reconnues dans « {CANONICAL[b][2]} ».",
                                           count=int(unk.sum())))

    # Fraîcheur
    last = None
    for c in ("actual_delivery_date", "order_date"):
        if c in parsed and parsed[c].notna().any():
            last = parsed[c].max() if last is None else max(last, parsed[c].max())
    if last is not None and not pd.isna(last):
        report.freshness_days = int((ref - last).days)
        if report.freshness_days > 60:
            report.issues.append(Issue(severity="warning", code="STALE_DATA",
                                       message=f"Données anciennes : dernière activité il y a {report.freshness_days} jours.",
                                       count=report.freshness_days))

    # Scores par dimension de qualité
    n = max(len(raw), 1)
    core = [report.completeness.get(c, 0) for c in ("order_id", "supplier_name", "order_date", "promised_date", "qty_ordered")
            if c in report.completeness]
    optional_present = [v for k, v in report.completeness.items() if k not in
                        ("order_id", "supplier_name", "order_date", "promised_date", "qty_ordered")]
    report.dimensions = {
        "complétude": round(sum(core) / len(core), 1) if core else 0.0,
        "unicité": round(100 * (1 - n_dup / n), 1),
        "validité": round(100 * max(0.0, 1 - (bad_dates_total + bad_nums_total) / n), 1),
        "cohérence": round(100 * max(0.0, 1 - incoherent / n), 1),
        "fraîcheur": 100.0 if (report.freshness_days is None or report.freshness_days <= 60)
        else max(0.0, round(100 - (report.freshness_days - 60) / 3, 1)),
    }
    report.enrichment = round(sum(optional_present) / len(optional_present), 1) if optional_present else 0.0
    return report
