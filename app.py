"""SupplyChain Intelligence Copilot — POC (données synthétiques). Interface Streamlit.

L'interface ne calcule rien : elle appelle le moteur analytique déterministe (src/analytics) et le Copilot (src/ai).
"""

from __future__ import annotations

import io
import os
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from src import ui
from src.ai import dashboard_builder as db
from src.ai.copilot import EXAMPLES, Copilot, CopilotAnswer
from src.ai.kpi_proposals import KPIProposal, activate
from src.ai.llm import LLMClient
from src.ai.plan import AnalysisPlan, DashboardConfig, Having, PeriodSpec, RowFilter
from src.ai.recommendations import generate_recommendations
from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.kpi_engine import CATALOG, DIMENSIONS, catalog_table, compute_by, compute_kpi
from src.analytics.order_scoring import FACTOR_LABELS as ORDER_FACTORS
from src.analytics.order_scoring import score_orders
from src.analytics.root_cause import DISCLAIMER as RC_DISCLAIMER
from src.analytics.root_cause import delay_reasons, root_cause_table, wilson_interval
from src.analytics.simulation import simulate_supplier_delay
from src.analytics.supplier_scoring import FACTOR_LABELS as SUP_FACTORS
from src.analytics.supplier_scoring import score_suppliers
from src.config import MAX_FILE_BYTES, RULES_VERSION, Settings
from src.data.loader import LoadError, LoadResult, load_bytes, load_path
from src.data.processor import Correction, enrich, normalize, resolve_as_of
from src.data.profiler import profile
from src.data.synthetic import write as write_synthetic
from src.data.validator import QualityReport, validate
from src.reporting.report_generator import build_report, to_csv_files, to_excel, to_pdf
from src.storage import ACTION_STATUSES, Store
from src.visualization import dashboard as viz

load_dotenv()
ROOT = Path(__file__).parent
st.set_page_config(page_title="SupplyChain Intelligence Copilot", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ["📥 Données", "📊 Vue d'ensemble", "💬 AI Copilot", "🧩 Dashboard Builder", "🏭 Fournisseurs", "📦 Commandes",
         "🚨 Anomalies & causes", "✅ Actions & alertes", "📑 Rapports", "📚 Catalogue & traçabilité"]

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
.poc-banner {background:#fff4e5;border:1px solid #f2c27a;border-radius:8px;padding:6px 12px;font-size:0.85rem;color:#7a4a00;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- données & cache
@dataclass
class Dataset:
    name: str
    source: str
    load: LoadResult
    report: QualityReport
    norm_df: pd.DataFrame
    corrections: list[Correction]
    imported_at: str

    @property
    def key(self) -> str:
        return f"{self.source}:{self.load.sha256}"


def build_dataset(content: bytes, filename: str, source: str) -> Dataset:
    lr = load_bytes(content, filename)
    rep = validate(lr)
    res = normalize(lr) if rep.is_valid else None
    return Dataset(filename, source, lr, rep, res.df if res else pd.DataFrame(), res.corrections if res else [],
                   datetime.now().isoformat(timespec="seconds"))


@st.cache_data(show_spinner=False)
def synthetic_dataset() -> Dataset:
    path = ROOT / "data" / "synthetic_orders.csv"
    if not path.exists():
        write_synthetic(ROOT / "data")
    lr = load_path(str(path))
    rep = validate(lr)
    res = normalize(lr)
    return Dataset("synthetic_orders.csv (données SYNTHÉTIQUES)", "synthetic", lr, rep, res.df, res.corrections,
                   datetime.now().isoformat(timespec="seconds"))


@st.cache_data(show_spinner=False, max_entries=8)
def cached_enrich(key: str, sjson: str, _norm: pd.DataFrame) -> pd.DataFrame:
    return enrich(_norm, Settings.model_validate_json(sjson))


@st.cache_data(show_spinner=False, max_entries=24)
def cached_suppliers(key: str, sjson: str, _df: pd.DataFrame) -> pd.DataFrame:
    return score_suppliers(_df, Settings.model_validate_json(sjson))


@st.cache_data(show_spinner=False, max_entries=24)
def cached_orders(key: str, sjson: str, _df: pd.DataFrame) -> pd.DataFrame:
    return score_orders(_df, Settings.model_validate_json(sjson))


@st.cache_data(show_spinner=False, max_entries=24)
def cached_anomalies(key: str, sjson: str, _df: pd.DataFrame) -> pd.DataFrame:
    return detect_anomalies(_df, Settings.model_validate_json(sjson))


@st.cache_data(show_spinner=False, max_entries=24)
def cached_recs(key: str, sjson: str, _df: pd.DataFrame):
    return generate_recommendations(_df, Settings.model_validate_json(sjson))


def ss(name: str, default):
    if name not in st.session_state:
        st.session_state[name] = default
    return st.session_state[name]


def get_store() -> Store:
    if "store" not in st.session_state:
        st.session_state.store = Store(session_id=ss("session_id", uuid.uuid4().hex))
        # KPI validés précédemment (ré-activés pour cette session)
        for row in st.session_state.store.list_custom_kpis("validé"):
            try:
                activate(KPIProposal.model_validate_json(row["proposal_json"]))
            except Exception:
                pass
    return st.session_state.store


# --------------------------------------------------------------------------- sidebar
def sidebar() -> tuple[Dataset, Settings, pd.DataFrame, pd.DataFrame, str]:
    st.sidebar.markdown("## 📦 SupplyChain Copilot")
    st.sidebar.caption("Plateforme d'aide à la décision Achats & Approvisionnement — **POC**")
    page = st.sidebar.radio("Navigation", PAGES, key="page", label_visibility="collapsed")

    ds: Dataset = ss("ds", None) or synthetic_dataset()
    st.session_state.ds = ds
    st.sidebar.divider()
    st.sidebar.markdown(f"**Jeu de données**  \n{ds.name}")
    st.sidebar.caption(f"{ds.report.n_rows} lignes · score qualité {ds.report.global_score:.0f}/100")
    if ds.source != "synthetic" and st.sidebar.button("↩️ Revenir aux données synthétiques", width="stretch"):
        st.session_state.ds = synthetic_dataset()
        st.rerun()

    if ds.norm_df.empty:
        st.sidebar.warning("Aucun jeu valide chargé.")
        return ds, Settings(), pd.DataFrame(), pd.DataFrame(), page

    default_asof = resolve_as_of(ds.norm_df).date()
    with st.sidebar.expander("⚙️ Paramètres de calcul"):
        as_of = st.date_input("Date de référence", value=default_asof, key=f"asof_{ds.key}")
        tol = st.number_input("Tolérance de livraison (jours)", 0, 30, 0, key="tol")
        soon = st.number_input("Échéance proche (jours)", 1, 60, 7, key="soon")
        min_obs = st.number_input("Observations minimales par KPI", 1, 100, 5, key="minobs",
                                  help="En dessous, le calcul est bloqué (données insuffisantes).")
        st.caption("Pondérations du Supplier Risk Score (hypothèses POC, normalisées)")
        w1 = st.slider("Historique des retards", 0.0, 1.0, 0.40, 0.05, key="w1")
        w2 = st.slider("Fréquence des retards", 0.0, 1.0, 0.25, 0.05, key="w2")
        w3 = st.slider("Commandes ouvertes", 0.0, 1.0, 0.20, 0.05, key="w3")
        w4 = st.slider("Confirmations manquantes", 0.0, 1.0, 0.15, 0.05, key="w4")
        st.caption("Pondérations de l'Order Risk Score")
        o1 = st.slider("Retard constaté", 0.0, 1.0, 0.25, 0.05, key="o1")
        o2 = st.slider("Proximité de l'échéance", 0.0, 1.0, 0.15, 0.05, key="o2")
        o3 = st.slider("Criticité", 0.0, 1.0, 0.15, 0.05, key="o3")
        o4 = st.slider("Risque fournisseur", 0.0, 1.0, 0.20, 0.05, key="o4")
        o5 = st.slider("Quantité restante", 0.0, 1.0, 0.10, 0.05, key="o5")
        o6 = st.slider("Absence de confirmation", 0.0, 1.0, 0.15, 0.05, key="o6")
    settings = Settings(as_of=as_of, tolerance_days=int(tol), due_soon_days=int(soon), min_obs=int(min_obs),
                        w_history=w1, w_frequency=w2, w_open=w3, w_confirm=w4,
                        ow_delay=o1, ow_proximity=o2, ow_criticality=o3, ow_supplier=o4, ow_quantity=o5, ow_confirmation=o6)
    sjson = settings.model_dump_json()
    df = cached_enrich(ds.key, sjson, ds.norm_df)
    as_of_ts = pd.Timestamp(as_of)
    df.attrs["as_of"] = as_of_ts

    # IA optionnelle
    with st.sidebar.expander("🤖 IA générative (optionnelle)"):
        key_env = os.environ.get("LLM_API_KEY", "")
        try:
            key_env = key_env or st.secrets.get("LLM_API_KEY", "")
        except Exception:
            pass
        use_llm = st.toggle("Interpréter les questions avec un LLM", value=False, key="use_llm",
                            help="Seule la question et le catalogue de KPI sont envoyés. Jamais de lignes de données.")
        user_key = st.text_input("Clé API (non enregistrée)", type="password", key="llm_key") if use_llm else ""
        st.caption("Sans LLM, un analyseur local à règles interprète les questions. Les chiffres sont **toujours** "
                   "calculés par le moteur Python.")
        st.session_state["llm"] = LLMClient(api_key=user_key or key_env) if use_llm and (user_key or key_env) else None

    # Filtres globaux
    with st.sidebar.expander("🔎 Filtres globaux"):
        dmin, dmax = df["promised_date"].min().date(), df["promised_date"].max().date()
        period = st.date_input("Échéance promise entre", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                               key=f"per_{ds.key}")
        sup_sel = st.multiselect("Fournisseurs", sorted(df["supplier_name"].dropna().unique()), key=f"sup_{ds.key}")
        cat_sel = st.multiselect("Catégories", sorted(df["category"].dropna().unique()), key=f"cat_{ds.key}")
        st_sel = st.multiselect("Statuts", sorted(df["status_label"].dropna().unique()), key=f"st_{ds.key}")
    fdf = df
    if isinstance(period, tuple) and len(period) == 2:
        fdf = fdf[(fdf["promised_date"].dt.date >= period[0]) & (fdf["promised_date"].dt.date <= period[1])]
    if sup_sel:
        fdf = fdf[fdf["supplier_name"].isin(sup_sel)]
    if cat_sel:
        fdf = fdf[fdf["category"].isin(cat_sel)]
    if st_sel:
        fdf = fdf[fdf["status_label"].isin(st_sel)]
    fdf = fdf.copy()
    fdf.attrs["as_of"] = as_of_ts
    fkey = f"{ds.key}|{sjson}|{period}|{sup_sel}|{cat_sel}|{st_sel}"

    st.sidebar.divider()
    st.sidebar.caption(f"Règles de calcul : `{RULES_VERSION}`")
    return ds, settings, df, fdf, page if not fkey else (page + "§" + fkey)


# --------------------------------------------------------------------------- rendu partagé
def render_dashboard(res: db.DashboardResult, kp: str) -> None:
    ui.metric_cards(res.cards, res.prev_cards, kp)
    for w in res.warnings:
        st.warning(w)
    if res.figures:
        cols = st.columns(2)
        for i, (_title, fig) in enumerate(res.figures):
            with cols[i % 2]:
                ui.show_fig(fig, f"{kp}_fig_{i}")
    if not res.table.empty:
        st.markdown("**Résultats détaillés**")
        t = res.table.copy()
        st.dataframe(ui.pretty(t), width="stretch", hide_index=True, key=f"{kp}_tbl")
    with st.expander("🔍 Explicabilité : KPI, formules, filtres, hypothèses"):
        st.dataframe(pd.DataFrame(res.explanation), width="stretch", hide_index=True, key=f"{kp}_exp")
        st.json(res.trace, expanded=False)


def render_recs(recs, store: Store, kp: str) -> None:
    for r in recs:
        icon = {"critique": "🔴", "élevé": "🟠", "modéré": "🟡", "faible": "🟢"}.get(r.priority, "⚪")
        with st.expander(f"{icon} [{r.priority}] {r.action} — {r.entity}"):
            st.markdown(f"**Problème** : {r.problem}")
            st.markdown("**Données justificatives** : " + " · ".join(r.evidence))
            st.markdown("**Facteurs contributifs** : " + " · ".join(r.factors))
            st.markdown(f"**Confiance** : {r.confidence} — **Limites** : {r.limits}")
            st.caption(f"Généré le {r.generated_at} · règle « {r.rule} » · validation humaine requise")
            if st.button("➕ Ajouter au suivi des actions", key=f"{kp}_add_{r.id}"):
                added = store.add_action(r.id, r.model_dump_json(), r.action, r.entity, r.priority)
                st.success("Ajoutée à l'espace de suivi." if added else "Déjà suivie.")


def render_answer(ans: CopilotAnswer, kp: str, store: Store) -> None:
    if ans.status == "unsupported":
        st.warning(ans.summary)
    elif ans.status == "ambiguous":
        st.info(ans.summary)
    elif ans.status == "insufficient":
        st.warning(ans.summary)
    else:
        st.markdown(ans.summary.replace("\n", "  \n"))
    if ans.changes:
        st.caption("Modifications appliquées : " + " · ".join(ans.changes))
    if ans.kpis and ans.dashboard is None:
        ui.metric_cards(ans.kpis[:8], None, kp)
    if ans.dashboard is not None:
        render_dashboard(ans.dashboard, kp)
    else:
        if ans.figures:
            cols = st.columns(2)
            for i, (_, fig) in enumerate(ans.figures):
                with cols[i % 2]:
                    ui.show_fig(fig, f"{kp}_f{i}")
        for i, (title, tdf) in enumerate(ans.tables):
            st.markdown(f"**{title}**")
            ui.show_df(tdf, key=f"{kp}_t{i}")
    if ans.recommendations:
        st.markdown("**Recommandations (soumises à validation humaine)**")
        render_recs(ans.recommendations[:6], store, kp)
    if ans.proposal is not None:
        p = ans.proposal
        c1, c2 = st.columns(2)
        if c1.button("✅ Valider et ajouter au catalogue", key=f"{kp}_val"):
            activate(p)
            store.save_custom_kpi(p.id, p.model_dump_json(), "validé")
            st.success(f"KPI « {p.name} » ajouté au catalogue (validation humaine enregistrée).")
        if c2.button("❌ Rejeter la proposition", key=f"{kp}_rej"):
            store.save_custom_kpi(p.id, p.model_dump_json(), "rejeté")
            st.info("Proposition rejetée.")
    if ans.report is not None:
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Rapport PDF", to_pdf(ans.report), "synthese.pdf", "application/pdf", key=f"{kp}_pdf")
        c2.download_button("⬇️ Rapport Excel", to_excel(ans.report), "synthese.xlsx", key=f"{kp}_xls")
    if ans.limits:
        with st.expander("⚠️ Limites de l'analyse"):
            for lim in ans.limits:
                st.markdown(f"- {lim}")
    if ans.plan is not None and ans.status in ("ok", "insufficient"):
        with st.expander("🔍 Plan d'analyse et traçabilité"):
            st.caption("L'IA comprend la question → plan structuré validé → calcul par le moteur Python → synthèse.")
            st.json(ans.trace or ans.plan.model_dump(mode="json"), expanded=False)
    if ans.suggestions:
        st.caption("Essayez par exemple :")
        for i, s_ in enumerate(ans.suggestions):
            if st.button(s_, key=f"{kp}_sg{i}"):
                st.session_state.pending_q = s_
                st.rerun()


# --------------------------------------------------------------------------- pages
def page_data(ds: Dataset, settings: Settings) -> None:
    st.title("📥 Données — import, qualité, traçabilité")
    st.markdown('<div class="poc-banner">POC : données exclusivement <b>synthétiques</b> par défaut. '
                "Les fichiers importés restent en mémoire de votre session (rien n'est écrit sur disque ni partagé). "
                "N'importez pas de données confidentielles sur un déploiement public.</div>", unsafe_allow_html=True)
    tab_import, tab_quality, tab_profile, tab_lineage = st.tabs(["Importer", "Rapport de qualité", "Profilage", "Traçabilité & monitoring"])

    with tab_import:
        c1, c2 = st.columns([3, 2])
        with c1:
            up = st.file_uploader(f"Fichier CSV ou Excel (≤ {MAX_FILE_BYTES // 1_000_000} Mo)", type=["csv", "xlsx", "txt"],
                                  key="uploader")
            if up is not None:
                try:
                    pending = build_dataset(up.getvalue(), up.name, "upload")
                    st.session_state.pending_ds = pending
                except LoadError as exc:
                    st.session_state.pop("pending_ds", None)
                    st.error(f"❌ Fichier rejeté : {exc}")
            pending = st.session_state.get("pending_ds")
            if pending is not None and up is not None:
                rep = pending.report
                st.subheader("Prévisualisation avant validation")
                mc = st.columns(4)
                mc[0].metric("Lignes", rep.n_rows)
                mc[1].metric("Colonnes", rep.n_cols)
                mc[2].metric("Score qualité", f"{rep.global_score:.0f}/100")
                mc[3].metric("Colonnes reconnues", f"{len(pending.load.mapping)}/{rep.n_cols}")
                st.dataframe(pending.load.raw.head(20), width="stretch", key="prev_raw")
                if pending.load.warnings:
                    for w in pending.load.warnings:
                        st.warning(w)
                if rep.errors:
                    st.error(f"{len(rep.errors)} erreur(s) bloquante(s) ou à corriger — voir « Rapport de qualité ».")
                    for e in rep.errors:
                        st.markdown(f"- **{e.message}** ({e.count} cas) {', '.join(e.examples)}")
                if pending.corrections:
                    st.markdown("**Corrections qui seront appliquées (aucune silencieuse)**")
                    for c in pending.corrections:
                        st.markdown(f"- {c.description} — {c.count} cas {', '.join(map(str, c.examples[:3]))}")
                b1, b2 = st.columns(2)
                if b1.button("✅ Valider et charger", disabled=not rep.is_valid, type="primary", width="stretch"):
                    st.session_state.ds = pending
                    hist = ss("import_history", [])
                    hist.append({"ts": pending.imported_at, "fichier": pending.name, "lignes": rep.n_rows,
                                 "colonnes": ",".join(sorted(pending.load.mapping))})
                    st.session_state.pop("pending_ds", None)
                    st.session_state.pop("chat", None)
                    st.rerun()
                if b2.button("🗑️ Rejeter le fichier", width="stretch"):
                    st.session_state.pop("pending_ds", None)
                    st.toast("Fichier rejeté : jeu précédent conservé.")
                    st.rerun()
                if not rep.is_valid:
                    st.caption("Chargement impossible tant que les colonnes obligatoires manquent ou que > 20 % des lignes sont en erreur.")
        with c2:
            st.markdown("**Colonnes attendues**")
            from src.data.schema import CANONICAL
            st.dataframe(pd.DataFrame([{"Colonne": k, "Libellé": v[2], "Obligatoire": "oui" if v[1] else "non"}
                                       for k, v in CANONICAL.items()]), width="stretch", hide_index=True, height=360, key="cols_exp")
            st.download_button("⬇️ Télécharger le jeu synthétique (CSV)", (ROOT / "data" / "synthetic_orders.csv").read_bytes()
                               if (ROOT / "data" / "synthetic_orders.csv").exists() else b"", "synthetic_orders.csv", "text/csv")

    rep = ds.report
    with tab_quality:
        st.subheader(f"Jeu actif : {ds.name}")
        cols = st.columns(len(rep.dimensions) + 1)
        cols[0].metric("Score global", f"{rep.global_score:.0f}/100")
        for i, (k, v) in enumerate(rep.dimensions.items()):
            cols[i + 1].metric(k.capitalize(), f"{v:.0f}/100")
        if rep.issues:
            st.dataframe(pd.DataFrame([{"Sévérité": i.severity, "Code": i.code, "Constat": i.message, "Cas": i.count,
                                        "Exemples": ", ".join(i.examples)} for i in rep.issues]),
                         width="stretch", hide_index=True, key="issues")
        else:
            st.success("Aucun problème de qualité détecté.")
        st.markdown("**Complétude par colonne (%)**")
        comp = pd.Series(rep.completeness).sort_values()
        fig = go.Figure(go.Bar(x=comp.values, y=comp.index, orientation="h", marker_color=viz.PALETTE["primary"]))
        fig.update_xaxes(range=[0, 100])
        ui.show_fig(viz._layout(fig, "", max(280, 22 * len(comp))), "compl")
        if ds.corrections:
            st.markdown("**Journal des corrections appliquées**")
            st.dataframe(pd.DataFrame([{"Code": c.code, "Description": c.description, "Cas": c.count,
                                        "Exemples": ", ".join(map(str, c.examples))} for c in ds.corrections]),
                         width="stretch", hide_index=True, key="corr")
        st.caption("Les données originales ne sont jamais modifiées : toute transformation est listée ci-dessus.")

    with tab_profile:
        if ds.norm_df.empty:
            st.info("Aucun jeu valide.")
        else:
            p = profile(ds.norm_df, exclude=("source_row", "dup_key", "confirmation_known", "blocked_known", "reminders_known"))
            st.dataframe(p, width="stretch", hide_index=True, key="profile")
            col = st.selectbox("Distribution d'une colonne", [c for c in p["colonne"] if c in ds.norm_df.columns], key="dist_col")
            vc = ds.norm_df[col].value_counts(dropna=False).head(15)
            ui.show_fig(viz._layout(go.Figure(go.Bar(x=vc.index.astype(str), y=vc.values, marker_color=viz.PALETTE["accent"])),
                                    f"Distribution : {col}", 320), "dist")

    with tab_lineage:
        st.markdown("**Data lineage** : chaque résultat est relié à ses sources, sa période, ses transformations et la version des règles.")
        st.json({"fichier": ds.name, "empreinte_sha256": ds.load.sha256, "chargé_le": ds.imported_at,
                 "lignes_brutes": rep.n_rows, "lignes_après_nettoyage": int(len(ds.norm_df)),
                 "colonnes_reconnues": ds.load.mapping, "colonnes_ignorées": ds.load.unmapped,
                 "transformations": [c.code for c in ds.corrections], "version_des_règles": RULES_VERSION,
                 "paramètres": settings.model_dump(mode="json")}, expanded=False)
        st.markdown("**Observabilité (basique)**")
        hist = ss("import_history", [])
        st.metric("Fraîcheur des données", f"{rep.freshness_days} j" if rep.freshness_days is not None else "n/d")
        if len(hist) >= 2:
            prev, cur = hist[-2], hist[-1]
            if prev["colonnes"] != cur["colonnes"]:
                st.warning("Changement de structure détecté entre les deux derniers imports.")
            var = (cur["lignes"] - prev["lignes"]) / max(prev["lignes"], 1)
            if abs(var) > 0.5:
                st.warning(f"Variation anormale du volume : {var:+.0%} de lignes.")
            st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True, key="hist")
        else:
            st.caption("Historique d'imports de cette session : surveillance de structure / volume dès le 2e import.")


def page_overview(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str) -> None:
    st.title("📊 Vue d'ensemble de la supply chain")
    st.caption(f"Date de référence {settings.as_of:%d/%m/%Y} · {len(fdf)} lignes / {fdf['order_key'].nunique()} commandes "
               "après filtres · KPI calculés par le moteur déterministe (survolez ❓ pour la formule).")
    if fdf.empty:
        st.warning("Aucune ligne avec les filtres actuels.")
        return
    sjson = settings.model_dump_json()
    ids1 = ["n_orders", "open_orders", "overdue_orders", "due_soon_orders"]
    ids2 = ["otd", "complete_rate", "recurrent_delay_suppliers", "overdue_value"]
    ui.metric_cards([compute_kpi(fdf, k, settings, source_df=df) for k in ids1], key="ov1")
    ui.metric_cards([compute_kpi(fdf, k, settings, source_df=df) for k in ids2], key="ov2")
    sc = cached_suppliers(fkey, sjson, fdf)
    c1, c2 = st.columns([3, 2])
    with c1:
        ui.show_fig(viz.fig_deliveries_by_month(fdf), "ov_month")
    with c2:
        ui.show_fig(viz.fig_status_donut(fdf), "ov_status")
    c3, c4 = st.columns(2)
    with c3:
        ui.show_fig(viz.fig_supplier_ranking(sc, 12), "ov_rank")
    with c4:
        ui.show_fig(viz.fig_delay_trend(fdf), "ov_delay")
    c5, c6 = st.columns(2)
    with c5:
        ui.show_fig(viz.fig_lead_time_hist(fdf), "ov_lead")
    with c6:
        ui.show_fig(viz.fig_supplier_scatter(sc), "ov_scatter")

    st.subheader("🚨 Alertes prioritaires")
    orders = cached_orders(fkey, sjson, fdf)
    anoms = cached_anomalies(fkey, sjson, fdf)
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("**Commandes à traiter en priorité**")
        if orders.empty:
            st.info("Aucune commande ouverte.")
        else:
            top = orders[orders["priority"].isin(["élevé", "critique"])].head(8)
            view = top[["order_id", "supplier_name", "priority", "risk_score", "overdue_days", "drivers"]]
            st.dataframe(ui.level_style(ui.pretty(view), "Priorité"), width="stretch", hide_index=True, key="ov_orders")
    with a2:
        st.markdown("**Signaux d'anomalie (sévérité élevée)**")
        if anoms.empty:
            st.info("Aucune anomalie.")
        else:
            top = anoms[anoms["severity"] == "élevé"].head(8)[["type_label", "entity", "detail"]]
            ui.show_df(top.rename(columns={"type_label": "type_label"}), key="ov_anoms")
    st.caption("Un signal est un point de revue, pas un verdict. Les scores sont des hypothèses de POC, non des probabilités.")


def page_copilot(df: pd.DataFrame, settings: Settings, ds: Dataset, store: Store) -> None:
    st.title("💬 AI Copilot — posez une question métier")
    st.caption("**L'IA comprend, le moteur calcule, l'IA explique.** Les chiffres viennent du moteur Python ; "
               "rien n'est modifié dans vos commandes ; les recommandations sont soumises à validation humaine.")
    ckey = f"{ds.key}|{settings.model_dump_json()}"
    if st.session_state.get("copilot_key") != ckey or "copilot" not in st.session_state:
        st.session_state.copilot = Copilot(df, settings, store, st.session_state.get("llm"), dataset_id=ds.key)
        st.session_state.copilot_key = ckey
        st.session_state.chat = []
    cp: Copilot = st.session_state.copilot
    cp.llm = st.session_state.get("llm")
    chat = ss("chat", [])

    if not chat:
        st.markdown("**Exemples tirés du cahier des charges**")
        cols = st.columns(2)
        examples = EXAMPLES + [
            "Compare les performances des fournisseurs sur les deux derniers trimestres",
            "Affiche les fournisseurs dont le taux de retard dépasse 20 %",
            "Quels sont les principaux points de blocage ?",
            "Propose-moi un indicateur pour mesurer les fournisseurs dont les délais deviennent progressivement moins fiables",
            "Quel serait l'impact si un fournisseur livrait cinq jours plus tard que prévu ?",
            "Quels KPI devrions-nous ajouter pour améliorer le pilotage ?",
        ]
        for i, e in enumerate(examples):
            if cols[i % 2].button(e, key=f"ex{i}", width="stretch"):
                st.session_state.pending_q = e
                st.rerun()

    prompt = st.chat_input("Ex. : « Analyse les retards par fournisseur »")
    prompt = prompt or st.session_state.pop("pending_q", None)
    if prompt:
        with st.spinner("Analyse en cours…"):
            ans = cp.ask(prompt)
        chat.append({"q": prompt, "a": ans})
        if cp.dashboard_config is not None:
            st.session_state.dash_cfg = cp.dashboard_config
            st.session_state.dash_ver = ss("dash_ver", 0) + 1
    for i, m in enumerate(chat):
        with st.chat_message("user"):
            st.write(m["q"])
        with st.chat_message("assistant"):
            render_answer(m["a"], f"c{i}", store)
    if chat and st.button("🧹 Nouvelle conversation"):
        st.session_state.chat = []
        cp.dashboard_config = None
        st.rerun()
    if st.session_state.get("llm") is None:
        st.caption("Mode local : analyseur à règles déterministe (aucun appel externe).")
    elif cp.last_llm_error:
        st.caption(f"⚠️ LLM indisponible ou sortie rejetée ({cp.last_llm_error}) : retour à l'analyseur local.")


def page_builder(df: pd.DataFrame, settings: Settings, store: Store) -> None:
    st.title("🧩 Dynamic KPI & Dashboard Builder")
    st.caption("Construisez un dashboard à la main ou laissez le Copilot le créer puis modifiez-le ici (ou en conversation).")
    cfg: DashboardConfig = ss("dash_cfg", None) or DashboardConfig(
        title="Retards par fournisseur", kpis=["otd", "late_rate", "late_count"], dimension="supplier_name")
    v = ss("dash_ver", 0)
    known = db.known_values(df)

    with st.form(f"builder_{v}"):
        c1, c2, c3 = st.columns(3)
        title = c1.text_input("Titre", cfg.title)
        kpis = c1.multiselect("KPI", list(CATALOG), default=[k for k in cfg.kpis if k in CATALOG],
                              format_func=lambda k: CATALOG[k].name)
        dim_opts = [None, *DIMENSIONS]
        dim = c2.selectbox("Dimension d'analyse", dim_opts, index=dim_opts.index(cfg.dimension),
                           format_func=lambda d: "— aucune (indicateurs globaux) —" if d is None else DIMENSIONS[d])
        split = c2.selectbox("Dimension supplémentaire (comparaison)", dim_opts, index=dim_opts.index(cfg.split_by),
                             format_func=lambda d: "— aucune —" if d is None else DIMENSIONS[d])
        chart = c2.selectbox("Type de graphique", ["bar", "line", "pie", "table"], index=["bar", "line", "pie", "table"].index(cfg.chart_type),
                             format_func={"bar": "Barres", "line": "Courbe", "pie": "Camembert", "table": "Tableau"}.get)
        pk = ["all", "last_days", "last_months", "last_quarters", "previous_quarter", "current_quarter", "current_month",
              "previous_month", "current_year"]
        plabels = {"all": "Toute la période", "last_days": "N derniers jours", "last_months": "N derniers mois",
                   "last_quarters": "N derniers trimestres", "previous_quarter": "Trimestre précédent",
                   "current_quarter": "Trimestre en cours", "current_month": "Mois en cours",
                   "previous_month": "Mois précédent", "current_year": "Année en cours"}
        pkind = c3.selectbox("Période (date promise)", pk, index=pk.index(cfg.period.kind), format_func=plabels.get)
        pn = c3.number_input("N (si applicable)", 1, 400, max(cfg.period.n, 2))
        compare = c3.checkbox("Comparer à la période précédente", cfg.compare_previous)
        gran = c3.radio("Granularité", ["line", "order"], index=["line", "order"].index(cfg.granularity),
                        format_func={"line": "Ligne de commande", "order": "Commande"}.get, horizontal=True)
        f1, f2, f3 = st.columns(3)
        sup_f = f1.multiselect("Filtrer fournisseurs", known.get("supplier_name", []),
                               default=next((f.value if isinstance(f.value, list) else [f.value] for f in cfg.row_filters
                                             if f.field == "supplier_name"), []))
        cat_f = f2.multiselect("Filtrer catégories", known.get("category", []),
                               default=next((f.value if isinstance(f.value, list) else [f.value] for f in cfg.row_filters
                                             if f.field == "category"), []))
        min_o = f3.number_input("Volume minimum (commandes)", 0, 1000, cfg.min_orders or 0)
        h1, h2, h3, h4 = st.columns(4)
        use_h = h1.checkbox("Seuil sur un KPI", bool(cfg.having))
        hk = h2.selectbox("KPI du seuil", list(CATALOG), index=list(CATALOG).index(cfg.having[0].kpi) if cfg.having else 1,
                          format_func=lambda k: CATALOG[k].name)
        hop = h3.selectbox("Opérateur", [">", ">=", "<", "<="], index=[">", ">=", "<", "<="].index(cfg.having[0].op) if cfg.having else 0)
        hval = h4.number_input("Valeur", value=float(cfg.having[0].value) if cfg.having else 20.0)
        top_n = st.number_input("Top N (0 = tous)", 0, 100, cfg.top_n or 0)
        go_btn = st.form_submit_button("🔄 Générer / mettre à jour", type="primary")

    if go_btn or "dash_cfg" not in st.session_state:
        try:
            filters = []
            if sup_f:
                filters.append(RowFilter(field="supplier_name", op="in", value=sup_f))
            if cat_f:
                filters.append(RowFilter(field="category", op="in", value=cat_f))
            cfg = DashboardConfig(
                title=title or "Dashboard", kpis=kpis or ["otd"], dimension=dim, split_by=split if split != dim else None,
                row_filters=filters, having=[Having(kpi=hk, op=hop, value=hval)] if use_h else [],
                min_orders=int(min_o) or None, period=PeriodSpec(kind=pkind, n=int(pn) if pkind.startswith("last_") else 0),
                compare_previous=compare, chart_type=chart, granularity=gran, top_n=int(top_n) or None)
            st.session_state.dash_cfg = cfg
            if "copilot" in st.session_state:
                st.session_state.copilot.dashboard_config = cfg
        except ValidationError as exc:
            st.error(f"Configuration invalide : {exc.errors()[0]['msg']}")
            return

    res = db.execute(df, cfg, settings)
    st.subheader(cfg.title)
    scope = cfg.describe(res.as_of)
    st.caption(f"Période : {res.period_label} · {res.n_lines} lignes · " + (" · ".join(scope) if scope else "aucun filtre"))
    render_dashboard(res, "bld")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**💾 Enregistrer cette configuration**")
        name = st.text_input("Nom du dashboard", cfg.title, key="save_name")
        if st.button("Enregistrer"):
            try:
                store.save_dashboard(name, cfg.model_dump_json())
                st.success("Dashboard enregistré pour consultation ultérieure.")
            except ValueError as exc:
                st.error(str(exc))
    with c2:
        st.markdown("**📂 Dashboards enregistrés**")
        saved = store.list_dashboards()
        if not saved:
            st.caption("Aucun dashboard enregistré.")
        else:
            sel = st.selectbox("Charger", [s_["name"] for s_ in saved], key="load_sel")
            b1, b2 = st.columns(2)
            if b1.button("Ouvrir"):
                row = next(s_ for s_ in saved if s_["name"] == sel)
                st.session_state.dash_cfg = DashboardConfig.model_validate_json(row["config_json"])
                st.session_state.dash_ver = v + 1
                st.rerun()
            if b2.button("Supprimer"):
                store.delete_dashboard(sel)
                st.rerun()


def page_suppliers(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str, store: Store) -> None:
    st.title("🏭 Supplier Intelligence")
    sjson = settings.model_dump_json()
    sc = cached_suppliers(fkey, sjson, fdf)
    if sc.empty:
        st.warning("Aucune donnée fournisseur avec les filtres actuels.")
        return
    st.caption("Le score est lissé selon le nombre d'observations : un fournisseur à historique faible est ramené vers la "
               "moyenne du portefeuille et signalé « confiance faible ». Pondérations = hypothèses POC, pas des probabilités.")
    lv = st.multiselect("Niveaux de risque", ["critique", "élevé", "modéré", "faible"], default=[], key="sup_lv")
    view = sc if not lv else sc[sc["level"].isin(lv)]
    cols = ["rank", "supplier_name", "risk_score", "level", "confidence", "n_obs", "n_orders", "late_rate", "avg_delay",
            "open_overdue", "unconfirmed", "drivers", "note"]
    st.dataframe(ui.level_style(ui.pretty(view[cols]), "Niveau"), width="stretch", hide_index=True, height=360, key="sup_tbl")
    c1, c2 = st.columns(2)
    with c1:
        ui.show_fig(viz.fig_supplier_ranking(sc, 15), "sp_rank")
    with c2:
        ui.show_fig(viz.fig_supplier_scatter(sc), "sp_scatter")

    st.subheader("Fiche fournisseur")
    name = st.selectbox("Fournisseur", list(sc["supplier_name"]), key="sup_sel")
    sdf = fdf[fdf["supplier_name"] == name]
    row = sc[sc["supplier_name"] == name].iloc[0]
    k1, k2 = st.columns([1, 3])
    with k1:
        st.metric("Supplier Risk Score", f"{row['risk_score']:.0f}/100", help="Score lissé (0–100).")
        st.markdown(f"Niveau : **{ui.badge(row['level'])}**  \nConfiance : **{row['confidence']}** (n={row['n_obs']})")
        if row["note"]:
            st.warning(row["note"])
        w = settings.supplier_weights()
        contrib = {SUP_FACTORS[k]: row[f"f_{k}"] * w[k] for k in w}
        fig = go.Figure(go.Bar(x=list(contrib.values()), y=list(contrib.keys()), orientation="h", marker_color=viz.PALETTE["accent"]))
        ui.show_fig(viz._layout(fig, "Contribution des facteurs (points)", 260), "sp_factors")
    with k2:
        ui.metric_cards([compute_kpi(sdf, k, settings, source_df=df) for k in
                         ["otd", "late_rate", "avg_delay", "complete_rate", "avg_lead_time", "unconfirmed_orders"]], key="sp_k")
        t = compute_by(sdf, "otd", "promised_month", settings)
        ui.show_fig(viz.fig_kpi(t, "promised_month", "mois", "OTD", "%", "line"), "sp_trend")
    t1, t2, t3 = st.tabs(["Historique des commandes", "Recommandations", "Anomalies"])
    with t1:
        hist = sdf.sort_values("promised_date", ascending=False)[
            ["order_id", "line_id", "order_date", "promised_date", "actual_delivery_date", "status_label", "qty_ordered",
             "qty_received", "delay_days", "criticality_label", "delay_reason"]].head(200)
        ui.show_df(hist, key="sp_hist")
        st.caption("Historique des commandes et des livraisons (200 dernières lignes).")
    with t2:
        recs = [r for r in cached_recs(fkey, sjson, fdf) if name in (r.entity, r.problem) or name in r.problem]
        if recs:
            render_recs(recs, store, "sp_rec")
        else:
            st.info("Aucune recommandation pour ce fournisseur.")
    with t3:
        an = cached_anomalies(fkey, sjson, fdf)
        mine = an[(an["entity"] == name) | an["detail"].str.startswith(name)] if not an.empty else an
        if mine.empty:
            st.info("Aucun signal d'anomalie.")
        else:
            ui.show_df(mine[["severity", "type_label", "date", "detail", "evidence", "method"]], key="sp_anom")


def page_orders(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str, store: Store) -> None:
    st.title("📦 Order Intelligence")
    sjson = settings.model_dump_json()
    orders = cached_orders(fkey, sjson, fdf)
    if orders.empty:
        st.info("Aucune commande ouverte avec les filtres actuels.")
        return
    cnt = orders["priority"].value_counts()
    cols = st.columns(5)
    cols[0].metric("Commandes ouvertes", len(orders))
    for i, lvl in enumerate(["critique", "élevé", "modéré", "faible"]):
        cols[i + 1].metric(ui.badge(lvl), int(cnt.get(lvl, 0)))
    st.caption("La priorité combine le score pondéré et des règles d'urgence/criticité. Elle appelle une relance ou une revue, "
               "jamais une action automatique.")
    pr = st.multiselect("Priorité", ["critique", "élevé", "modéré", "faible"], default=["critique", "élevé"], key="ord_pr")
    sup = st.multiselect("Fournisseur", sorted(orders["supplier_name"].unique()), key="ord_sup")
    view = orders[orders["priority"].isin(pr)] if pr else orders
    if sup:
        view = view[view["supplier_name"].isin(sup)]
    cols = ["rank", "order_id", "supplier_name", "priority", "risk_score", "criticality_label", "overdue_days", "days_to_due",
            "remaining_qty", "value_remaining", "missing_confirmation", "blocked", "drivers", "missing_info"]
    st.dataframe(ui.level_style(ui.pretty(view[cols]), "Priorité"), width="stretch", hide_index=True, height=380, key="ord_tbl")
    if view.empty:
        return
    st.subheader("Détail d'une commande")
    oid = st.selectbox("Commande", list(view["order_id"]), key="ord_sel")
    o = orders[orders["order_id"] == oid].iloc[0]
    c1, c2 = st.columns([2, 3])
    with c1:
        st.metric("Order Risk Score", f"{o['risk_score']:.0f}/100")
        st.markdown(f"Priorité : **{ui.badge(o['priority'])}** · Fournisseur : **{o['supplier_name']}**")
        st.markdown(f"Facteurs : {o['drivers']}")
        if o["missing_info"]:
            st.warning(f"Informations manquantes : {o['missing_info']}")
    with c2:
        w = settings.order_weights()
        contrib = {ORDER_FACTORS[k]: o["factors"][k] * w[k] for k in w}
        fig = go.Figure(go.Bar(x=list(contrib.values()), y=list(contrib.keys()), orientation="h", marker_color=viz.PALETTE["primary"]))
        ui.show_fig(viz._layout(fig, "Contribution des facteurs (points)", 280), "ord_factors")
    ui.show_df(fdf[fdf["order_id"] == oid][["order_id", "line_id", "supplier_name", "promised_date", "status_label", "qty_ordered",
                                           "qty_received", "remaining_qty", "criticality_label", "is_confirmed", "blocked"]],
               key="ord_lines")
    recs = [r for r in cached_recs(fkey, sjson, fdf) if r.entity == oid]
    if recs:
        render_recs(recs, store, "ord_rec")
    st.subheader("Autres points de vigilance")
    t1, t2, t3 = st.tabs(["Sans confirmation", "Livraisons partielles", "Bloquées"])
    with t1:
        x = fdf[fdf["missing_confirmation"]][["order_id", "supplier_name", "order_date", "promised_date", "age_days", "criticality_label"]]
        ui.show_df(x.sort_values("age_days", ascending=False), key="ord_unc")
    with t2:
        x = fdf[fdf["is_partial"]][["order_id", "supplier_name", "promised_date", "qty_ordered", "qty_received", "status_label"]]
        ui.show_df(x, key="ord_part")
    with t3:
        x = fdf[fdf["is_open"] & fdf["blocked"]][["order_id", "supplier_name", "promised_date", "remaining_qty", "criticality_label"]]
        ui.show_df(x, key="ord_blk") if len(x) else st.info("Aucune commande bloquée.")


def page_anomalies(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str) -> None:
    st.title("🚨 Anomalies, causes racines, simulation")
    sjson = settings.model_dump_json()
    t1, t2, t3, t4 = st.tabs(["Anomalies", "Causes racines", "Simulation de scénario", "Prédiction (hors POC)"])
    with t1:
        an = cached_anomalies(fkey, sjson, fdf)
        if an.empty:
            st.success("Aucune anomalie détectée.")
        else:
            c1, c2 = st.columns(2)
            types = c1.multiselect("Types", sorted(an["type_label"].unique()), key="an_t")
            sev = c2.multiselect("Sévérité", ["élevé", "modéré", "faible"], default=["élevé", "modéré"], key="an_s")
            v = an
            if types:
                v = v[v["type_label"].isin(types)]
            if sev:
                v = v[v["severity"].isin(sev)]
            counts = an.groupby(["type_label", "severity"]).size().reset_index(name="n")
            fig = go.Figure()
            for s_, col in zip(["élevé", "modéré", "faible"], [viz.PALETTE["bad"], viz.PALETTE["warn"], viz.PALETTE["grey"]]):
                c = counts[counts["severity"] == s_]
                fig.add_bar(x=c["type_label"], y=c["n"], name=s_, marker_color=col)
            fig.update_layout(barmode="stack")
            ui.show_fig(viz._layout(fig, "Signaux par type et sévérité", 320), "an_chart")
            ui.show_df(v[["severity", "type_label", "entity", "date", "detail", "evidence", "method"]], key="an_tbl", height=420)
            st.caption("Méthodes : règles métier, IQR (k=3), z-score, fenêtres glissantes 90 j, Isolation Forest (si n ≥ 300 réceptions). "
                       "Un signal est un point de revue ; des faux positifs sont possibles.")
    with t2:
        st.info(RC_DISCLAIMER)
        rc = root_cause_table(fdf, settings)
        if rc.empty:
            st.warning("Données insuffisantes.")
        else:
            only = st.toggle("Afficher uniquement les écarts significatifs", value=True, key="rc_only")
            ui.show_df(rc[rc["signal"] != "—"] if only else rc, key="rc_tbl", height=360)
        dr = delay_reasons(fdf)
        if not dr.empty:
            fig = go.Figure(go.Bar(x=dr["retards"], y=dr["motif_déclaré"], orientation="h", marker_color=viz.PALETTE["accent"]))
            fig.update_yaxes(autorange="reversed")
            ui.show_fig(viz._layout(fig, "Motifs de retard DÉCLARÉS (non vérifiés)", 300), "rc_reasons")
    with t3:
        st.markdown("**Et si un fournisseur livrait N jours plus tard que prévu ?**")
        open_sup = sorted(fdf[fdf["is_open"]]["supplier_name"].unique())
        if not open_sup:
            st.info("Aucune commande ouverte à simuler.")
        else:
            c1, c2 = st.columns(2)
            sup = c1.selectbox("Fournisseur", open_sup, key="sim_sup")
            days = c2.slider("Décalage (jours)", 1, 30, 5, key="sim_days")
            sim = simulate_supplier_delay(fdf, sup, days, settings)
            m = st.columns(4)
            m[0].metric("Commandes concernées", sim.n_orders)
            m[1].metric("Lignes basculant en retard", sim.n_newly_late)
            m[2].metric("Commandes changeant de niveau", sim.n_escalated)
            m[3].metric("Valeur du solde concerné", f"{sim.exposure_value:,.0f} €".replace(",", " ") if sim.exposure_value is not None else "n/d")
            if not sim.changes.empty:
                ui.show_df(sim.changes.drop(columns=["niveau_avant", "niveau_après"], errors="ignore"), key="sim_tbl")
            for lim in sim.limits:
                st.warning(lim)
    with t4:
        st.warning("**Prédiction ML : volontairement hors du périmètre du POC.** Un modèle prédictif ne sera proposé qu'après "
                   "validation de la qualité, du volume et de la représentativité des données, avec une évaluation sur des "
                   "données séparées dans le temps (aucune information future dans les variables d'entraînement).")
        st.markdown("En attendant, voici une **estimation historique** (pas une prédiction) : taux de retard observé par "
                    "fournisseur avec son intervalle de confiance à 95 % (Wilson). Un intervalle large = peu d'observations.")
        ev = fdf[fdf["evaluable"]]
        rows = []
        for name, g in ev.groupby("supplier_name"):
            lo, hi = wilson_interval(int(g["is_late"].sum()), len(g))
            rows.append({"supplier_name": name, "n_obs": len(g), "taux_retard_observé_%": round(g["is_late"].mean() * 100, 1),
                         "IC95_bas_%": round(lo * 100, 1), "IC95_haut_%": round(hi * 100, 1)})
        est = pd.DataFrame(rows).sort_values("taux_retard_observé_%", ascending=False)
        ui.show_df(est, key="est_tbl", height=360)


def page_actions(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str, store: Store) -> None:
    st.title("✅ Actions & alertes")
    st.caption("Toute recommandation est soumise à validation humaine. Aucune action réelle (e-mail, commande) n'est exécutée par le POC.")
    sjson = settings.model_dump_json()
    t1, t2, t3 = st.tabs(["Recommandations proposées", "Suivi des actions", "Alertes (simulation)"])
    with t1:
        recs = cached_recs(fkey, sjson, fdf)
        if not recs:
            st.info("Aucune recommandation.")
        else:
            st.markdown(f"{len(recs)} recommandation(s) — les plus prioritaires d'abord.")
            render_recs(recs, store, "act_rec")
    with t2:
        acts = store.list_actions()
        rate, n = store.followed_rate()
        c1, c2, c3 = st.columns(3)
        c1.metric("Actions suivies", len(acts))
        c2.metric("Taux de recommandations suivies", f"{rate:.0f} %" if rate is not None else "n/d",
                  help="(validées + en cours + résolues) / (toutes les recommandations examinées)")
        c3.metric("Examinées", n)
        if not acts:
            st.info("Aucune action suivie. Ajoutez des recommandations depuis l'onglet précédent.")
        else:
            tbl = pd.DataFrame(acts)[["id", "priority", "entity", "title", "status", "owner", "comment", "rejection_reason",
                                      "created_at", "closed_at"]]
            st.dataframe(tbl, width="stretch", hide_index=True, key="act_tbl")
            st.subheader("Traiter une recommandation")
            sel = st.selectbox("Action", [a["id"] for a in acts], format_func=lambda i: next(
                f"{a['entity']} — {a['title']}" for a in acts if a["id"] == i), key="act_sel")
            cur = next(a for a in acts if a["id"] == sel)
            with st.form("act_form"):
                f1, f2 = st.columns(2)
                status = f1.selectbox("Statut", ACTION_STATUSES, index=ACTION_STATUSES.index(cur["status"]))
                owner = f2.text_input("Responsable", cur["owner"] or "")
                comment = st.text_area("Commentaire", cur["comment"] or "")
                reason = st.text_input("Motif de rejet (obligatoire si rejetée)", cur["rejection_reason"] or "")
                if st.form_submit_button("Enregistrer", type="primary"):
                    try:
                        store.update_action(sel, status=status, owner=owner, comment=comment, rejection_reason=reason)
                        st.success("Action mise à jour (historique conservé).")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
            st.markdown("**Historique des modifications**")
            st.dataframe(pd.DataFrame(store.action_history(sel)), width="stretch", hide_index=True, key="act_hist")
    with t3:
        st.markdown("Seuils d'alerte configurables (valeurs à valider avec les responsables). **Simulation : aucun envoi réel.**")
        c1, c2, c3 = st.columns(3)
        otd_thr = c1.number_input("Alerte si OTD (%) <", 0, 100, 70)
        risk_thr = c2.number_input("Alerte si risque fournisseur ≥", 0, 100, 50)
        over_thr = c3.number_input("Alerte si commandes en retard ≥", 0, 1000, 10)
        alerts = []
        otd = compute_kpi(fdf, "otd", settings, source_df=df)
        if otd.value is not None and otd.value < otd_thr:
            alerts.append(("🔴", f"OTD global {otd.value:.1f} % < {otd_thr} % (n={otd.n_obs})"))
        sc = cached_suppliers(fkey, sjson, fdf)
        for _, r in sc[(sc["risk_score"] >= risk_thr) & (sc["n_obs"] >= settings.min_obs)].iterrows():
            alerts.append(("🟠", f"{r['supplier_name']} : risque {r['risk_score']:.0f}/100 ({r['level']}, n={r['n_obs']})"))
        od = compute_kpi(fdf, "overdue_orders", settings, source_df=df)
        if od.value is not None and od.value >= over_thr:
            alerts.append(("🟠", f"{od.value:.0f} commandes en retard (seuil {over_thr})"))
        if alerts:
            for ic, msg in alerts:
                st.warning(f"{ic} {msg} — *alerte simulée, aucun message envoyé*")
        else:
            st.success("Aucune alerte avec ces seuils.")


def page_reports(df: pd.DataFrame, fdf: pd.DataFrame, settings: Settings, fkey: str) -> None:
    st.title("📑 Reporting & revue d'activité")
    st.caption("Le rapport distingue **observations factuelles**, **interprétations** et **propositions d'action**.")
    opts = {"90 derniers jours": PeriodSpec(kind="last_days", n=90), "30 derniers jours": PeriodSpec(kind="last_days", n=30),
            "Trimestre précédent": PeriodSpec(kind="previous_quarter"), "Trimestre en cours": PeriodSpec(kind="current_quarter"),
            "6 derniers mois": PeriodSpec(kind="last_months", n=6), "Année en cours": PeriodSpec(kind="current_year")}
    choice = st.selectbox("Période de performance", list(opts), key="rep_period")
    if st.button("📝 Générer le rapport", type="primary") or "report" in st.session_state:
        if st.session_state.get("report_for") != (fkey, choice):
            with st.spinner("Génération…"):
                st.session_state.report = build_report(fdf, settings, opts[choice])
                st.session_state.report_for = (fkey, choice)
        rc = st.session_state.report
        st.subheader(rc.title)
        st.caption(f"Date de référence {rc.as_of:%d/%m/%Y} · {rc.period_label} · généré le {rc.generated_at}")
        a, b, c = st.columns(3)
        with a:
            st.markdown("### 1. Faits")
            for t in rc.facts:
                st.markdown(f"- {t}")
        with b:
            st.markdown("### 2. Interprétations")
            for t in rc.interpretations:
                st.markdown(f"- {t}")
        with c:
            st.markdown("### 3. Propositions")
            for t in rc.proposals:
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
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for fn, data in to_csv_files(rc).items():
                z.writestr(fn, data)
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Export PDF", to_pdf(rc), "revue_activite.pdf", "application/pdf", width="stretch")
        d2.download_button("⬇️ Export Excel", to_excel(rc), "revue_activite.xlsx", width="stretch",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d3.download_button("⬇️ Export CSV (zip)", buf.getvalue(), "revue_activite_csv.zip", "application/zip", width="stretch")


def page_catalog(df: pd.DataFrame, settings: Settings, ds: Dataset, store: Store) -> None:
    st.title("📚 Catalogue de KPI & traçabilité")
    t1, t2, t3 = st.tabs(["Catalogue de KPI", "Historique des analyses (rejouables)", "À propos du POC"])
    with t1:
        st.caption("Référentiel analytique central : chaque KPI a une définition, une formule, des champs requis, des exclusions et des limites.")
        fam = st.selectbox("Famille", ["Toutes", *sorted({k.family for k in CATALOG.values()})])
        tbl = catalog_table(None if fam == "Toutes" else fam)
        avail = []
        from src.analytics.kpi_engine import missing_fields
        for k in tbl["id"]:
            m = missing_fields(df, CATALOG[k])
            avail.append("✅ calculable" if not m else "⚠️ manque : " + ", ".join(m))
        tbl.insert(2, "Disponibilité", avail)
        st.dataframe(tbl.drop(columns=["id"]), width="stretch", hide_index=True, height=520, key="cat_tbl")
        st.markdown("**Règles de calcul obligatoires**")
        st.markdown("""
1. Les commandes annulées sont exclues. 2. Une livraison non échue n'est jamais un retard. 3. Sans date réelle, jamais un succès
(ouverte échue = retard ; clôturée sans date = exclue). 4. Retard non imputable au fournisseur → exclu et compté. 5. Le nombre
d'observations est affiché. 6. Données insuffisantes → calcul bloqué. 7. Hypothèses documentées. 8. Livraison partielle = non complète.
9. Commande ≠ ligne (granularité au choix). 10. Volumes et distributions affichés à côté des moyennes.""")
    with t2:
        hist = store.list_analyses(50)
        if not hist:
            st.info("Aucune analyse enregistrée dans cette session. Posez une question au Copilot.")
        for h in hist:
            with st.expander(f"{h['ts']} — {h['question'][:90]}  ·  {h['intent']}"):
                st.caption(f"Jeu : {h['dataset_hash']} · règles {h['rules_version']}")
                st.markdown(h["summary"][:600])
                if st.button("▶️ Rejouer sur les données actuelles", key=f"rp_{h['id']}"):
                    plan = AnalysisPlan.model_validate_json(h["plan_json"])
                    cp = st.session_state.get("copilot") or Copilot(df, settings, store, None, ds.key)
                    render_answer(cp.run_plan(plan), f"rp{h['id']}", store)
    with t3:
        st.markdown(f"""
### SupplyChain Intelligence Copilot — Proof of Concept
**Principe : l'IA comprend, le moteur analytique calcule, l'IA explique.** Aucun chiffre ne provient d'un LLM.

- **Données** : exclusivement synthétiques (aucun lien avec Cailabs). Import CSV/Excel contrôlé en taille et en format.
- **Moteur** : KPI documentés, scores explicables (lissage selon n), anomalies (règles, IQR, z-score, Isolation Forest si n ≥ 300).
- **IA** : analyseur local à règles par défaut ; LLM optionnel (question + catalogue seulement, sortie validée par schéma).
- **Sécurité** : aucun code ni SQL exécuté depuis une question, injections de prompt neutralisées, secrets hors dépôt.
- **Limites** : POC non validé par l'entreprise ; pondérations = hypothèses ; pas de prédiction ML ; pas d'intégration ERP.
- Version des règles : `{RULES_VERSION}`.
""")


# --------------------------------------------------------------------------- main
def main() -> None:
    ds, settings, df, fdf, page_token = sidebar()
    page, _, fkey = page_token.partition("§")
    store = get_store()
    if page == PAGES[0] or ds.norm_df.empty:
        page_data(ds, settings)
        return
    st.markdown('<div class="poc-banner">⚠️ <b>POC</b> sur données <b>synthétiques</b> — non validé par l\'entreprise. '
                "Les scores sont des hypothèses pondérées, pas des probabilités. Décisions soumises à validation humaine.</div>",
                unsafe_allow_html=True)
    if page == PAGES[1]:
        page_overview(df, fdf, settings, fkey)
    elif page == PAGES[2]:
        page_copilot(df, settings, ds, store)
    elif page == PAGES[3]:
        page_builder(df, settings, store)
    elif page == PAGES[4]:
        page_suppliers(df, fdf, settings, fkey, store)
    elif page == PAGES[5]:
        page_orders(df, fdf, settings, fkey, store)
    elif page == PAGES[6]:
        page_anomalies(df, fdf, settings, fkey)
    elif page == PAGES[7]:
        page_actions(df, fdf, settings, fkey, store)
    elif page == PAGES[8]:
        page_reports(df, fdf, settings, fkey)
    else:
        page_catalog(df, settings, ds, store)


main()
