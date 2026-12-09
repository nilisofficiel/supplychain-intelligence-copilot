"""Construction et exécution de dashboards à partir d'une DashboardConfig validée (CDC §3.3 / §5.3).

L'exécution est 100 % déterministe (KPI engine). Le langage naturel ne sert qu'à produire/modifier la config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.ai.intent_parser import (
    detect_chart,
    detect_dimension,
    detect_having,
    detect_kpis,
    detect_min_orders,
    detect_top_n,
    detect_values,
    norm,
    parse_period,
    sanitize,
)
from src.ai.plan import DashboardConfig, Having, PeriodSpec, RowFilter
from src.analytics.kpi_engine import CATALOG, DIMENSIONS, KPIResult, compute_by, compute_kpi
from src.config import RULES_VERSION, Settings
from src.data.processor import as_of_of
from src.visualization import dashboard as viz

PERIOD_DIMS = ("promised_month", "promised_quarter")


@dataclass
class DashboardResult:
    config: DashboardConfig
    as_of: pd.Timestamp
    period_label: str
    n_lines: int
    n_orders: int
    cards: list[KPIResult]
    prev_cards: list[KPIResult] | None
    table: pd.DataFrame
    figures: list[tuple[str, object]]
    explanation: list[dict]
    warnings: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


def known_values(df: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in ("supplier_name", "category", "country", "criticality_label"):
        if f in df:
            vals = sorted({str(v) for v in df[f].dropna().unique()})
            if f == "criticality_label":
                vals = [v for v in vals if v != "Non renseignée"]
            out[f] = vals
    return out


def _filter_df(df: pd.DataFrame, filters: list[RowFilter]) -> pd.DataFrame:
    d = df
    for f in filters:
        col = d[f.field].astype("string")
        vals = f.value if isinstance(f.value, list) else [f.value]
        if f.op == "eq":
            d = d[col.isin(vals)]
        elif f.op == "ne":
            d = d[~col.isin(vals)]
        elif f.op == "in":
            d = d[col.isin(vals)]
        elif f.op == "contains":
            d = d[col.str.contains(str(vals[0]), case=False, na=False)]
    return d


def apply_scope(df: pd.DataFrame, config: DashboardConfig, window: tuple[pd.Timestamp, pd.Timestamp] | None = None
                ) -> pd.DataFrame:
    """Filtre période (sur la date promise) + filtres de ligne."""
    d = _filter_df(df, config.row_filters)
    if window is not None:
        start, end = window
        d = d[(d["promised_date"] > start) & (d["promised_date"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]
    return d


def _breakdown(d: pd.DataFrame, kpi: str, dim: str, split: str | None, settings: Settings, gran: str) -> pd.DataFrame:
    if not split:
        return compute_by(d, kpi, dim, settings, gran)
    parts = []
    for lvl, g in d.groupby(split, dropna=True, observed=True):
        t = compute_by(g, kpi, dim, settings, gran)
        t[split] = lvl
        parts.append(t)
    if not parts:
        return pd.DataFrame(columns=[dim, "value", "raw_value", "n_obs", "n_excluded", "sufficient", "n_orders", split])
    return pd.concat(parts, ignore_index=True)


def _cmp(op: str, a: float, b: float) -> bool:
    return {">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[op]


def execute(df: pd.DataFrame, config: DashboardConfig, settings: Settings | None = None) -> DashboardResult:
    s = settings or Settings()
    as_of = as_of_of(df)
    start, end, label = config.period.resolve(as_of)
    window = (start, end) if start is not None else None
    d = apply_scope(df, config, window)
    warnings: list[str] = []

    prev_d = None
    if config.compare_previous:
        prev = config.period.previous(as_of)
        if prev is None:
            warnings.append("Comparaison impossible sans période définie (choisir un trimestre, un mois, etc.).")
        else:
            prev_d = apply_scope(df, config, (prev[0], prev[1]))

    kpis = list(config.kpis)
    for h in config.having:
        if h.kpi not in kpis:
            kpis.append(h.kpi)
    if not kpis:
        kpis = ["otd", "late_rate", "n_orders"]
    shown = [k for k in kpis if k in config.kpis] or kpis

    cards = [compute_kpi(d, k, s, config.granularity, source_df=df) for k in shown]
    prev_cards = [compute_kpi(prev_d, k, s, config.granularity, source_df=df) for k in shown] if prev_d is not None else None
    for c in cards:
        if not c.available:
            warnings.append(f"« {c.name} » indisponible : {c.note}")
        elif not c.sufficient and c.value is None:
            warnings.append(f"« {c.name} » : {c.note}")
    if d.empty:
        warnings.append("Aucune ligne sur le périmètre sélectionné (période / filtres).")

    table = pd.DataFrame()
    figures: list[tuple[str, object]] = []
    dim, split = config.dimension, config.split_by
    if dim and not d.empty:
        long: dict[str, pd.DataFrame] = {}
        prev_long: dict[str, pd.DataFrame] = {}
        usable = [k for k in kpis if compute_kpi(d, k, s, config.granularity, source_df=df).available]
        for k in usable:
            long[k] = _breakdown(d, k, dim, split, s, config.granularity)
            if prev_d is not None and not prev_d.empty:
                prev_long[k] = _breakdown(prev_d, k, dim, split, s, config.granularity)
        if usable:
            base = long[usable[0]]
            [dim] + ([split] if split else [])
            if split:
                wide = base[[dim]].drop_duplicates().set_index(dim)
                for k in usable:
                    pv = long[k].pivot_table(index=dim, columns=split, values="value", aggfunc="first")
                    pv.columns = [f"{CATALOG[k].name} · {c}" for c in pv.columns]
                    wide = wide.join(pv)
                wide["Commandes"] = d.groupby(dim)["order_key"].nunique()
                wide = wide.reset_index()
            else:
                wide = base[[dim, "n_obs", "n_orders"]].rename(columns={"n_obs": "Observations", "n_orders": "Commandes"})
                for k in usable:
                    wide = wide.merge(long[k][[dim, "value"]].rename(columns={"value": CATALOG[k].name}), on=dim, how="left")
                    if k in prev_long:
                        pv = prev_long[k][[dim, "value"]].rename(columns={"value": f"{CATALOG[k].name} (préc.)"})
                        wide = wide.merge(pv, on=dim, how="left")
                        wide[f"Δ {CATALOG[k].name}"] = wide[CATALOG[k].name] - wide[f"{CATALOG[k].name} (préc.)"]
            # seuils (having) et volumes minimums
            if config.min_orders:
                before = len(wide)
                wide = wide[wide["Commandes"] >= config.min_orders]
                if before - len(wide):
                    warnings.append(f"{before - len(wide)} groupe(s) écarté(s) : moins de {config.min_orders} commandes.")
            for h in config.having:
                col = CATALOG[h.kpi].name
                if col in wide.columns:
                    ok = wide[col].map(lambda v, h=h: v is not None and not pd.isna(v) and _cmp(h.op, float(v), h.value))
                    dropped_na = int(wide[col].isna().sum())
                    wide = wide[ok]
                    if dropped_na:
                        warnings.append(f"{dropped_na} groupe(s) sans valeur fiable (données insuffisantes) non évalué(s) "
                                        f"pour « {h.label()} ».")
            first = CATALOG[usable[0]]
            if dim in PERIOD_DIMS:
                wide = wide.sort_values(dim)
            elif not split:
                wide = wide.sort_values(first.name, ascending=bool(first.higher_is_better), na_position="last")
            if config.top_n:
                wide = wide.head(config.top_n)
            table = wide.reset_index(drop=True)
            keep = set(table[dim]) if not table.empty else set()
            for k in [k for k in usable if k in shown][:4]:
                t = long[k][long[k][dim].isin(keep)]
                p = prev_long.get(k)
                if p is not None:
                    p = p[p[dim].isin(keep)]
                figures.append((CATALOG[k].name, viz.fig_kpi(t, dim, DIMENSIONS[dim], CATALOG[k].name, CATALOG[k].unit,
                                                             config.chart_type, p, split, config.top_n)))
    elif not d.empty and shown:
        k = shown[0]
        if compute_kpi(d, k, s, config.granularity, source_df=df).available and d["promised_month"].nunique() > 1:
            t = compute_by(d, k, "promised_month", s, config.granularity)
            p = None
            if prev_d is not None and not prev_d.empty:
                p = compute_by(prev_d, k, "promised_month", s, config.granularity)
            figures.append((f"{CATALOG[k].name} — évolution mensuelle",
                            viz.fig_kpi(t, "promised_month", "mois", CATALOG[k].name, CATALOG[k].unit, "line", p)))

    explanation = []
    for k in kpis:
        kd = CATALOG[k]
        res = next((c for c in cards if c.kpi_id == k), None)
        explanation.append({"KPI": kd.name, "Définition": kd.definition, "Formule": kd.formula,
                            "Champs": ", ".join(kd.fields), "Exclusions": kd.exclusions, "Limites": kd.limits,
                            "Observations": res.n_obs if res else None, "Exclues": res.n_excluded if res else None})
    trace = {
        "période": label, "date_de_référence": str(as_of.date()), "lignes_analysées": int(len(d)),
        "filtres": [f.label() for f in config.row_filters], "seuils": [h.label() for h in config.having],
        "volume_min_commandes": config.min_orders, "granularité": "commande" if config.granularity == "order" else "ligne",
        "tolérance_jours": s.tolerance_days, "observations_min": s.min_obs, "version_des_règles": RULES_VERSION,
        "kpis": kpis, "dimension": dim, "comparaison": bool(config.compare_previous),
        "hypothèses": ["Période appliquée à la date promise.", "Annulées exclues ; non échues non comptées en retard."],
    }
    return DashboardResult(config=config, as_of=as_of, period_label=label, n_lines=len(d),
                           n_orders=int(d["order_key"].nunique()) if not d.empty else 0, cards=cards,
                           prev_cards=prev_cards, table=table, figures=figures, explanation=explanation,
                           warnings=warnings, trace=trace)


# --------------------------------------------------------------------------- conversation : modifier un dashboard

FOLLOWUP = re.compile(
    r"^(et |puis |ajoute|rajoute|retire|enleve|supprime|change|modifie|passe|remplace|filtre|garde|limite|trie|"
    r"montre aussi|affiche aussi|compare aussi)|uniquement|seulement|en plus|\baussi\b|a la place|reinitialise")


def is_followup(question: str) -> bool:
    return bool(FOLLOWUP.search(norm(sanitize(question))))


def apply_instruction(config: DashboardConfig, question: str,
                      known: dict[str, list[str]] | None = None) -> tuple[DashboardConfig, list[str]]:
    """Applique une instruction de modification (ajout KPI, période, filtre, seuil, graphique, dimension…).
    Retourne (nouvelle config, liste des changements). Liste vide = instruction non comprise."""
    t = norm(sanitize(question))
    new = config.model_copy(deep=True)
    changes: list[str] = []

    if re.search(r"(supprime|enleve|retire|reinitialise|efface) (tous )?(les )?filtres?", t):
        if new.row_filters or new.having or new.min_orders:
            new.row_filters, new.having, new.min_orders = [], [], None
            changes.append("Filtres et seuils réinitialisés")

    kpis = detect_kpis(t)
    if kpis:
        if re.search(r"retire|enleve|supprime|sans ", t):
            gone = [k for k in kpis if k in new.kpis]
            new.kpis = [k for k in new.kpis if k not in gone]
            changes += [f"KPI retiré : {CATALOG[k].name}" for k in gone]
        elif re.search(r"remplace|a la place|passe sur", t):
            new.kpis = list(kpis)
            changes.append("KPI remplacés : " + ", ".join(CATALOG[k].name for k in kpis))
        else:
            added = [k for k in kpis if k not in new.kpis]
            new.kpis += added
            changes += [f"KPI ajouté : {CATALOG[k].name}" for k in added]

    period, compare = parse_period(t)
    if period.kind != "all" and period != new.period:
        new.period = period
        changes.append("Période : " + period.resolve(pd.Timestamp("2026-01-01"))[2].split(" (")[0])
    if compare and not new.compare_previous:
        new.compare_previous = True
        if new.period.kind == "all":
            new.period = PeriodSpec(kind="current_quarter")
            changes.append("Période par défaut : trimestre en cours (nécessaire à la comparaison)")
        changes.append("Comparaison avec la période précédente activée")

    for f in detect_values(t, known):
        new.row_filters = [x for x in new.row_filters if x.field != f.field] + [f]
        changes.append("Filtre : " + f.label())

    n = detect_min_orders(t)
    if n:
        new.min_orders = n
        changes.append(f"Volume minimum : {n} commandes")
    for h in detect_having(t, new.kpis[0] if new.kpis else None):
        new.having = [x for x in new.having if x.kpi != h.kpi] + [h]
        if h.kpi not in new.kpis:
            new.kpis.append(h.kpi)
        changes.append("Seuil : " + h.label())

    chart = detect_chart(t) if re.search(r"camembert|pie|donut|courbe|ligne|histogramme|barres?|tableau|colonnes", t) else None
    if chart and chart != new.chart_type:
        new.chart_type = chart  # type: ignore[assignment]
        changes.append(f"Type de graphique : {chart}")

    dim = detect_dimension(t)
    if dim:
        if new.dimension is None:
            new.dimension = dim
            changes.append(f"Dimension : {DIMENSIONS[dim]}")
        elif dim != new.dimension and dim != new.split_by:
            if re.search(r"ajoute|en plus|aussi|dimension|croise", t):
                new.split_by = dim
                changes.append(f"Dimension supplémentaire : {DIMENSIONS[dim]}")
            else:
                new.dimension = dim
                changes.append(f"Dimension : {DIMENSIONS[dim]}")

    if re.search(r"niveau (de la )?commande|par commande", t) and new.granularity != "order":
        new.granularity = "order"
        changes.append("Granularité : commande")
    if re.search(r"niveau (de la )?ligne", t) and new.granularity != "line":
        new.granularity = "line"
        changes.append("Granularité : ligne")
    top = detect_top_n(t)
    if top:
        new.top_n = top
        changes.append(f"Top {top}")
    return new, changes


_ = (Having,)
