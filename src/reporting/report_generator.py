"""Rapport d'activité : synthèse en trois niveaux distincts (faits / interprétations / propositions) + exports."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from src.ai.plan import PeriodSpec
from src.ai.recommendations import Recommendation, generate_recommendations
from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.kpi_engine import CATALOG, KPIResult, compute_kpi
from src.analytics.order_scoring import score_orders
from src.analytics.root_cause import delay_reasons
from src.analytics.supplier_scoring import score_suppliers
from src.config import RULES_VERSION, Settings
from src.data.processor import as_of_of

PERF_KPIS = ["otd", "late_rate", "avg_delay", "avg_lead_time", "complete_rate"]
STATE_KPIS = ["open_orders", "overdue_orders", "due_soon_orders", "unconfirmed_orders", "overdue_value",
              "high_risk_orders", "at_risk_value"]

DISCLAIMER = ("Document généré par un POC sur des données synthétiques ou importées, non validé par l'entreprise. "
              "Les scores sont des hypothèses pondérées, pas des probabilités. Les recommandations sont soumises à "
              "validation humaine ; aucune action n'est exécutée automatiquement.")


@dataclass
class ReportContent:
    title: str
    as_of: pd.Timestamp
    period_label: str
    facts: list[str] = field(default_factory=list)
    interpretations: list[str] = field(default_factory=list)
    proposals: list[str] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)
    kpis: list[KPIResult] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def _window(df: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    if start is None:
        return df
    return df[(df["promised_date"] > start) & (df["promised_date"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]


def _fmt(r: KPIResult) -> str:
    return f"{r.name} : {r.display()} (n={r.n_obs})" if r.available and r.value is not None else \
        f"{r.name} : {r.note or 'n/d'}"


def build_report(df: pd.DataFrame, settings: Settings | None = None, period: PeriodSpec | None = None,
                 recommendations: list[Recommendation] | None = None, title: str = "Revue d'activité Achats & Approvisionnement",
                 ) -> ReportContent:
    s = settings or Settings()
    as_of = as_of_of(df)
    period = period or PeriodSpec(kind="last_days", n=90)
    start, end, label = period.resolve(as_of)
    cur = _window(df, start, end)
    prev_w = period.previous(as_of)
    prev = _window(df, prev_w[0], prev_w[1]) if prev_w else None

    rc = ReportContent(title=title, as_of=as_of, period_label=label)
    perf = [compute_kpi(cur, k, s, source_df=df) for k in PERF_KPIS]
    perf_prev = {k: compute_kpi(prev, k, s, source_df=df) for k in PERF_KPIS} if prev is not None else {}
    state = [compute_kpi(df, k, s) for k in STATE_KPIS]
    rc.kpis = perf + state

    rc.facts.append(f"Date de référence : {as_of:%d/%m/%Y} — période de performance : {label} "
                    f"({len(cur)} lignes, {cur['order_key'].nunique()} commandes).")
    rc.facts += [_fmt(r) for r in perf]
    rc.facts += [_fmt(r) for r in state if r.available]

    sup = score_suppliers(df, s)
    orders = score_orders(df, s, supplier_scores=sup)
    anom = detect_anomalies(df, s)
    recs = recommendations if recommendations is not None else generate_recommendations(df, s, anomalies=anom)
    rc.recommendations = recs

    # --- interprétations (distinctes des faits)
    o, op = perf[0], perf_prev.get("otd")
    if o.value is not None and op is not None and op.value is not None:
        delta = o.value - op.value
        sense = "amélioration" if delta > 1 else "dégradation" if delta < -1 else "stabilité"
        rc.interpretations.append(
            f"OTD : {sense} de {delta:+.1f} pts vs période précédente ({op.value:.1f} % sur n={op.n_obs}). "
            "L'écart est indicatif : à confirmer si n est faible.")
    if not sup.empty:
        risky = sup[sup["level"].isin(["élevé", "critique"]) & (sup["n_obs"] >= s.min_obs)]
        rc.interpretations.append(
            f"{len(risky)} fournisseur(s) présentent un risque élevé ou critique (n ≥ {s.min_obs})"
            + (" : " + ", ".join(risky["supplier_name"].head(5)) + "." if len(risky) else "."))
        low_n = sup[sup["n_obs"] < s.min_obs]
        if len(low_n):
            rc.interpretations.append(
                f"{len(low_n)} fournisseur(s) ont un historique trop court (n < {s.min_obs}) : leur score est lissé "
                "et ne permet pas de conclure.")
    if not orders.empty:
        n_crit = int(orders["priority"].isin(["élevé", "critique"]).sum())
        rc.interpretations.append(f"{n_crit} commande(s) ouvertes sont de priorité élevée ou critique.")
    reasons = delay_reasons(cur)
    if not reasons.empty:
        top = reasons.iloc[0]
        rc.interpretations.append(
            f"Motif de retard le plus déclaré : « {top['motif_déclaré']} » ({top['part_%']:.0f} % des retards). "
            "Motif déclaratif, non vérifié ; association ≠ cause.")
    if not anom.empty:
        rc.interpretations.append(f"{len(anom)} signal(aux) d'anomalie à revoir ({int((anom['severity'] == 'élevé').sum())} de sévérité élevée).")

    # --- propositions
    for r in recs[:6]:
        rc.proposals.append(f"[{r.priority}] {r.action} — {r.problem}")
    if not rc.proposals:
        rc.proposals.append("Aucune action prioritaire identifiée par les règles actuelles.")

    rc.limits = [
        "Les KPI excluent les commandes annulées, les livraisons non échues et les retards non imputables au fournisseur.",
        f"Observations minimales par KPI : {s.min_obs} (en dessous, le calcul est bloqué).",
        "Pondérations des scores = hypothèses de POC à valider avec les utilisateurs métier.",
        f"Version des règles : {RULES_VERSION}.",
    ]
    rc.tables = {
        "KPI": pd.DataFrame([{"KPI": r.name, "Valeur": r.display(), "Observations": r.n_obs, "Exclues": r.n_excluded,
                              "Note": r.note} for r in rc.kpis]),
        "Fournisseurs": sup.drop(columns=["note"], errors="ignore") if not sup.empty else sup,
        "Commandes prioritaires": orders.drop(columns=["factors"], errors="ignore").head(30) if not orders.empty else orders,
        "Anomalies": anom.head(60),
        "Recommandations": pd.DataFrame([r.row() for r in recs]),
    }
    return rc


# --------------------------------------------------------------------------- exports

def to_excel(rc: ReportContent) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        syn = ([("Faits", t) for t in rc.facts] + [("Interprétation", t) for t in rc.interpretations] +
               [("Proposition", t) for t in rc.proposals] + [("Limite", t) for t in rc.limits] +
               [("Avertissement", DISCLAIMER)])
        pd.DataFrame(syn, columns=["Niveau", "Contenu"]).to_excel(xw, sheet_name="Synthèse", index=False)
        for name, t in rc.tables.items():
            if t is None or t.empty:
                continue
            t2 = t.copy()
            for c in t2.columns:
                if pd.api.types.is_datetime64_any_dtype(t2[c]):
                    t2[c] = t2[c].dt.strftime("%Y-%m-%d")
            t2.to_excel(xw, sheet_name=name[:30], index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max((len(str(c.value)) if c.value is not None else 0) for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
    return buf.getvalue()


def to_csv_files(rc: ReportContent) -> dict[str, bytes]:
    out = {}
    for name, t in rc.tables.items():
        if t is not None and not t.empty:
            out[f"{name.lower().replace(' ', '_')}.csv"] = t.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    return out


def _latin(s: str) -> str:
    rep = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "·": "-", "→": "->", "≥": ">=",
           "≤": "<=", "≠": "!=", "€": "EUR", "Δ": "delta", "œ": "oe", "Œ": "OE", "≈": "~", "•": "-", "×": "x",
           "\u202f": " ", "\u00a0": " ", "∈": "in"}
    for k, v in rep.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def to_pdf(rc: ReportContent) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    W = pdf.w - pdf.l_margin - pdf.r_margin

    def h1(t: str) -> None:
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(31, 78, 121)
        pdf.multi_cell(W, 8, _latin(t), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def h2(t: str) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(224, 122, 31)
        pdf.multi_cell(W, 7, _latin(t), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 30, 30)

    def bullet(t: str) -> None:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 30, 30)
        pdf.set_x(pdf.l_margin + 3)
        pdf.multi_cell(W - 3, 5, _latin("- " + t), new_x="LMARGIN", new_y="NEXT")

    def table(df: pd.DataFrame, cols: list[str], widths: list[float], max_rows: int = 15) -> None:
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(223, 230, 238)
        for c, w in zip(cols, widths, strict=False):
            pdf.cell(w, 6, _latin(str(c))[:28], border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for _, r in df.head(max_rows).iterrows():
            for c, w in zip(cols, widths, strict=False):
                v = r[c]
                txt = f"{v:.1f}" if isinstance(v, float) else str(v)
                pdf.cell(w, 5.5, _latin(txt)[: int(w / 1.9)], border=1)
            pdf.ln()

    h1(rc.title)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(W, 5, _latin(f"Date de reference : {rc.as_of:%d/%m/%Y} - Periode : {rc.period_label} - "
                                f"Genere le {rc.generated_at}"), new_x="LMARGIN", new_y="NEXT")
    h2("1. Observations factuelles")
    for t in rc.facts:
        bullet(t)
    h2("2. Interpretations (a valider)")
    for t in rc.interpretations:
        bullet(t)
    h2("3. Propositions d'action (validation humaine requise)")
    for t in rc.proposals:
        bullet(t)
    sup = rc.tables.get("Fournisseurs")
    if sup is not None and not sup.empty:
        h2("Classement des fournisseurs (Supplier Risk Score)")
        table(sup, ["rank", "supplier_name", "risk_score", "level", "confidence", "n_obs"], [10, 62, 24, 24, 26, 20])
    ords = rc.tables.get("Commandes prioritaires")
    if ords is not None and not ords.empty:
        h2("Commandes prioritaires")
        table(ords, ["order_id", "supplier_name", "priority", "risk_score", "overdue_days"], [28, 64, 26, 26, 26], 12)
    h2("Limites et hypotheses")
    for t in rc.limits:
        bullet(t)
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(W, 4.5, _latin(DISCLAIMER), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


_ = CATALOG
