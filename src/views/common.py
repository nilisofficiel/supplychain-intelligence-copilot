"""État partagé, caches et composants réutilisables par toutes les pages."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import ui
from src.ai import dashboard_builder as db
from src.ai.copilot import Copilot, CopilotAnswer
from src.ai.kpi_proposals import KPIProposal, activate
from src.ai.recommendations import generate_recommendations
from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.order_scoring import score_orders
from src.analytics.supplier_scoring import score_suppliers
from src.config import Settings
from src.data.loader import LoadResult, load_bytes, load_path
from src.data.processor import Correction, enrich, normalize
from src.data.synthetic import write as write_synthetic
from src.data.validator import QualityReport, validate
from src.reporting.report_generator import to_excel, to_pdf
from src.storage import Store

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- jeu de données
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


# --------------------------------------------------------------------------- contexte de page
@dataclass
class Ctx:
    ds: Dataset
    settings: Settings
    df: pd.DataFrame  # toutes les lignes enrichies
    fdf: pd.DataFrame  # après filtres globaux
    fkey: str
    store: Store

    @property
    def sjson(self) -> str:
        return self.settings.model_dump_json()

    def suppliers(self) -> pd.DataFrame:
        return cached_suppliers(self.fkey, self.sjson, self.fdf)

    def orders(self) -> pd.DataFrame:
        return cached_orders(self.fkey, self.sjson, self.fdf)

    def anomalies(self) -> pd.DataFrame:
        return cached_anomalies(self.fkey, self.sjson, self.fdf)

    def recs(self):
        return cached_recs(self.fkey, self.sjson, self.fdf)


def ss(name: str, default):
    if name not in st.session_state:
        st.session_state[name] = default
    return st.session_state[name]


def get_store() -> Store:
    if "store" not in st.session_state:
        st.session_state.store = Store(session_id=ss("session_id", uuid.uuid4().hex))
        for row in st.session_state.store.list_custom_kpis("validé"):  # KPI validés : réactivés pour cette session
            try:
                activate(KPIProposal.model_validate_json(row["proposal_json"]))
            except Exception:
                pass
    return st.session_state.store


def goto(page: str) -> None:
    """Callback de navigation (à passer à on_click)."""
    st.session_state.page = page


def get_copilot(ctx: Ctx) -> Copilot:
    if st.session_state.get("copilot_key") != ctx.fkey or "copilot" not in st.session_state:
        st.session_state.copilot = Copilot(ctx.fdf, ctx.settings, ctx.store, st.session_state.get("llm"),
                                           dataset_id=ctx.ds.key)
        st.session_state.copilot_key = ctx.fkey
    cp: Copilot = st.session_state.copilot
    cp.llm = st.session_state.get("llm")
    return cp


# --------------------------------------------------------------------------- barre de question à l'IA
def ask_bar(key: str, examples: list[str], placeholder: str = "Ex. : Quels fournisseurs ont le plus de retards ce trimestre ?",
            title: str = "✨ Demandez une analyse à l'IA",
            subtitle: str = "Décrivez en français ce que vous voulez voir. L'IA choisit les bons KPI, le moteur calcule, "
                            "vous pouvez ensuite épingler le résultat dans votre tableau de bord.") -> str | None:
    """Champ de saisie + exemples cliquables. Retourne la question à traiter (une seule fois), sinon None."""
    with st.container(border=True):
        st.markdown(f'<p class="ask-title">{title}</p><p class="ask-sub">{subtitle}</p>', unsafe_allow_html=True)
        with st.form(f"ask_form_{key}", clear_on_submit=True, border=False):
            c1, c2 = st.columns([6, 1])
            q = c1.text_input("Votre demande", placeholder=placeholder, label_visibility="collapsed", key=f"ask_in_{key}")
            sent = c2.form_submit_button("Analyser", type="primary", width="stretch")
        chosen = None
        if examples:
            cols = st.columns(len(examples))
            for i, e in enumerate(examples):
                if cols[i].button(e, key=f"ask_ex_{key}_{i}", width="stretch"):
                    chosen = e
    if sent and q.strip():
        return q.strip()
    return chosen or st.session_state.pop("pending_q", None)


# --------------------------------------------------------------------------- rendus partagés
def render_dashboard(res: db.DashboardResult, kp: str, compact: bool = False) -> None:
    if not compact or res.config.dimension is None:
        ui.metric_cards(res.cards, res.prev_cards, kp)
    if res.warnings:
        if compact:
            st.caption("⚠️ " + " · ".join(res.warnings))
        else:
            for w in res.warnings:
                st.warning(w)
    if res.figures:
        shown = res.figures[:2] if compact else res.figures
        per_row = min(2, len(shown))
        cols = st.columns(per_row)
        for i, (_title, fig) in enumerate(shown):
            with cols[i % per_row]:
                ui.show_fig(fig, f"{kp}_fig_{i}", card=not compact)
    if not res.table.empty:
        if compact:
            with st.expander("Voir le tableau"):
                ui.show_df(res.table, key=f"{kp}_tbl")
        else:
            st.markdown("**Résultats détaillés**")
            ui.show_df(res.table, key=f"{kp}_tbl")
    if not compact:
        with st.expander("🔍 Comment ce résultat est calculé (KPI, formules, filtres, hypothèses)"):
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


def render_answer(ans: CopilotAnswer, kp: str, store: Store, compact: bool = False) -> None:
    """Affiche une réponse de l'IA : synthèse, chiffres calculés, tableaux, graphiques, limites."""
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
        render_dashboard(ans.dashboard, kp, compact=compact)
    else:
        if ans.figures:
            cols = st.columns(1 if compact else 2)
            for i, (_, fig) in enumerate(ans.figures):
                with cols[i % len(cols)]:
                    ui.show_fig(fig, f"{kp}_f{i}")
        for i, (title, tdf) in enumerate(ans.tables):
            st.markdown(f"**{title}**")
            ui.show_df(tdf, key=f"{kp}_t{i}", level_col="Priorité" if "priority" in tdf.columns else None)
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
    if not compact and ans.plan is not None and ans.status in ("ok", "insufficient"):
        with st.expander("🔍 Plan d'analyse et traçabilité"):
            st.caption("L'IA comprend la question → plan structuré validé → calcul par le moteur Python → synthèse.")
            st.json(ans.trace or ans.plan.model_dump(mode="json"), expanded=False)
    if not compact and ans.suggestions:
        st.caption("Essayez par exemple :")
        for i, s_ in enumerate(ans.suggestions):
            if st.button(s_, key=f"{kp}_sg{i}"):
                st.session_state.pending_q = s_
                st.rerun()
