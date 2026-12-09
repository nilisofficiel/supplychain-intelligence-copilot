"""Reporting : revue d'activité à télécharger (PDF, Excel, CSV)."""

from __future__ import annotations

import io
import zipfile

import streamlit as st

from src import ui
from src.ai.plan import PeriodSpec
from src.reporting.report_generator import build_report, to_csv_files, to_excel, to_pdf
from src.views.common import Ctx


def render(ctx: Ctx) -> None:
    ui.page_header("📑 Rapports", "Une revue d'activité prête à partager. Elle distingue les **faits**, "
                   "les **interprétations** et les **propositions d'action**.")
    opts = {"90 derniers jours": PeriodSpec(kind="last_days", n=90), "30 derniers jours": PeriodSpec(kind="last_days", n=30),
            "Trimestre précédent": PeriodSpec(kind="previous_quarter"), "Trimestre en cours": PeriodSpec(kind="current_quarter"),
            "6 derniers mois": PeriodSpec(kind="last_months", n=6), "Année en cours": PeriodSpec(kind="current_year")}
    c1, c2 = st.columns([3, 1])
    choice = c1.selectbox("Période de performance", list(opts), key="rep_period")
    c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    clicked = c2.button("📝 Générer le rapport", type="primary", width="stretch")
    if not (clicked or "report" in st.session_state):
        ui.empty_state("Aucun rapport généré.", "Choisissez une période puis cliquez sur « Générer le rapport ».")
        return
    if st.session_state.get("report_for") != (ctx.fkey, choice):
        with st.spinner("Génération…"):
            st.session_state.report = build_report(ctx.fdf, ctx.settings, opts[choice])
            st.session_state.report_for = (ctx.fkey, choice)
    rc = st.session_state.report
    st.subheader(rc.title)
    st.caption(f"Date de référence {rc.as_of:%d/%m/%Y} · {rc.period_label} · généré le {rc.generated_at}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fn, data in to_csv_files(rc).items():
            z.writestr(fn, data)
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Export PDF", to_pdf(rc), "revue_activite.pdf", "application/pdf", width="stretch")
    d2.download_button("⬇️ Export Excel", to_excel(rc), "revue_activite.xlsx", width="stretch",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d3.download_button("⬇️ Export CSV (zip)", buf.getvalue(), "revue_activite_csv.zip", "application/zip", width="stretch")
    a, b, c = st.columns(3)
    for col, title, items in ((a, "1. Faits", rc.facts), (b, "2. Interprétations", rc.interpretations),
                              (c, "3. Propositions", rc.proposals)):
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            for t in items:
                st.markdown(f"- {t}")
    with st.expander("Limites et hypothèses"):
        for t in rc.limits:
            st.markdown(f"- {t}")
    for name in ("Fournisseurs", "Commandes prioritaires", "Anomalies"):
        tdf = rc.tables.get(name)
        if tdf is not None and not tdf.empty:
            with st.expander(name):
                cols = [c_ for c_ in tdf.columns if c_ not in ("factors", "note", "type_label")] if name != "Anomalies" else \
                    ["severity", "type_label", "entity", "detail"]
                ui.show_df(tdf[cols], key=f"rep_{name}")
