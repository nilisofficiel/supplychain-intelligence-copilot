"""Données : import contrôlé, rapport de qualité, profilage, traçabilité."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.config import MAX_FILE_BYTES, RULES_VERSION
from src.data.loader import LoadError
from src.data.profiler import profile
from src.data.schema import CANONICAL
from src.views.common import ROOT, Ctx, Dataset, build_dataset, ss
from src.visualization import dashboard as viz


def render(ds: Dataset, settings, ctx: Ctx | None = None) -> None:
    ui.page_header("📥 Données", "Importez vos commandes (CSV ou Excel). La qualité est contrôlée et chaque correction est tracée "
                   "avant qu'un seul chiffre ne soit calculé.")
    st.markdown('<div class="poc-banner">POC : données exclusivement <b>synthétiques</b> par défaut. Les fichiers importés restent '
                "dans la mémoire de votre session (rien n'est écrit sur disque ni partagé). N'importez pas de données "
                "confidentielles sur un déploiement public.</div>", unsafe_allow_html=True)
    t_import, t_quality, t_profile, t_lineage = st.tabs(["Importer", "Qualité des données", "Profilage", "Traçabilité"])
    with t_import:
        _import_tab()
    rep = ds.report
    with t_quality:
        _quality_tab(ds)
    with t_profile:
        _profile_tab(ds)
    with t_lineage:
        _lineage_tab(ds, settings, rep)


def _import_tab() -> None:
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader(f"Fichier CSV ou Excel (≤ {MAX_FILE_BYTES // 1_000_000} Mo)", type=["csv", "xlsx", "txt"],
                              key="uploader")
        if up is not None:
            try:
                st.session_state.pending_ds = build_dataset(up.getvalue(), up.name, "upload")
            except LoadError as exc:
                st.session_state.pop("pending_ds", None)
                st.error(f"❌ Fichier rejeté : {exc}")
        pending = st.session_state.get("pending_ds")
        if pending is not None and up is not None:
            rep = pending.report
            ui.section("Prévisualisation avant validation")
            mc = st.columns(4)
            for col, (label, val) in zip(mc, [("Lignes", rep.n_rows), ("Colonnes", rep.n_cols),
                                              ("Score qualité", f"{rep.global_score:.0f}/100"),
                                              ("Colonnes reconnues", f"{len(pending.load.mapping)}/{rep.n_cols}")], strict=True):
                with col, st.container(border=True):
                    st.metric(label, val)
            st.dataframe(pending.load.raw.head(20), width="stretch", key="prev_raw")
            for w in pending.load.warnings:
                st.warning(w)
            if rep.errors:
                st.error(f"{len(rep.errors)} erreur(s) bloquante(s) ou à corriger — voir « Qualité des données ».")
                for e in rep.errors:
                    st.markdown(f"- **{e.message}** ({e.count} cas) {', '.join(e.examples)}")
            if pending.corrections:
                st.markdown("**Corrections qui seront appliquées (aucune n'est silencieuse)**")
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
    with c2, st.container(border=True):
        st.markdown("**Colonnes attendues**")
        st.dataframe(pd.DataFrame([{"Colonne": k, "Libellé": v[2], "Obligatoire": "oui" if v[1] else "non"}
                                   for k, v in CANONICAL.items()]), width="stretch", hide_index=True, height=330, key="cols_exp")
        path = ROOT / "data" / "synthetic_orders.csv"
        st.download_button("⬇️ Télécharger le jeu synthétique (CSV)", path.read_bytes() if path.exists() else b"",
                           "synthetic_orders.csv", "text/csv")


def _quality_tab(ds: Dataset) -> None:
    rep = ds.report
    st.subheader(f"Jeu actif : {ds.name}")
    cols = st.columns(len(rep.dimensions) + 1)
    with cols[0], st.container(border=True):
        st.metric("Score global", f"{rep.global_score:.0f}/100")
    for i, (k, v) in enumerate(rep.dimensions.items()):
        with cols[i + 1], st.container(border=True):
            st.metric(k.capitalize(), f"{v:.0f}/100")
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


def _profile_tab(ds: Dataset) -> None:
    if ds.norm_df.empty:
        st.info("Aucun jeu valide.")
        return
    p = profile(ds.norm_df, exclude=("source_row", "dup_key", "confirmation_known", "blocked_known", "reminders_known"))
    st.dataframe(p, width="stretch", hide_index=True, key="profile")
    col = st.selectbox("Distribution d'une colonne", [c for c in p["colonne"] if c in ds.norm_df.columns], key="dist_col")
    vc = ds.norm_df[col].value_counts(dropna=False).head(15)
    ui.show_fig(viz._layout(go.Figure(go.Bar(x=vc.index.astype(str), y=vc.values, marker_color=viz.PALETTE["accent"])),
                            f"Distribution : {col}", 320), "dist")


def _lineage_tab(ds: Dataset, settings, rep) -> None:
    st.markdown("**Data lineage** : chaque résultat est relié à ses sources, sa période, ses transformations et la version des règles.")
    st.json({"fichier": ds.name, "empreinte_sha256": ds.load.sha256, "chargé_le": ds.imported_at,
             "lignes_brutes": rep.n_rows, "lignes_après_nettoyage": int(len(ds.norm_df)),
             "colonnes_reconnues": ds.load.mapping, "colonnes_ignorées": ds.load.unmapped,
             "transformations": [c.code for c in ds.corrections], "version_des_règles": RULES_VERSION,
             "paramètres": settings.model_dump(mode="json")}, expanded=False)
    st.markdown("**Observabilité (basique)**")
    hist = ss("import_history", [])
    with st.container(border=True):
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
