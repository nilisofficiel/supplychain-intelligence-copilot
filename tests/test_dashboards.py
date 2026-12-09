"""Modèle de tableau de bord personnalisable + recommandation de KPI."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.ai.kpi_recommender import recommend_kpis
from src.ai.plan import DashboardConfig
from src.analytics.kpi_engine import CATALOG
from src.dashboards import PRESETS, Layout, Widget, blank_layout, load_layout


def test_every_preset_is_valid_and_non_empty():
    for name, (desc, make) in PRESETS.items():
        lay = make()
        assert desc and lay.name == name and lay.widgets
        assert all(k in CATALOG for k in lay.used_kpis())


def test_widget_validation_rejects_unknown_kpi_and_inconsistent_blocks():
    with pytest.raises(ValidationError):
        Widget(kind="kpis", kpis=["inconnu"])
    with pytest.raises(ValidationError):
        Widget(kind="kpis", kpis=[])
    with pytest.raises(ValidationError):
        Widget(kind="chart", chart_id="nope")
    with pytest.raises(ValidationError):
        Widget(kind="kpi_chart")
    w = Widget(kind="chart", chart_id="status")
    assert w.title  # titre par défaut


def test_layout_operations():
    lay = blank_layout()
    a = Widget(kind="kpis", kpis=["otd"], size="full")
    b = Widget(kind="chart", chart_id="status")
    c = Widget(kind="chart", chart_id="delay_trend")
    for w in (a, b, c):
        lay.add(w)
    lay.move(c.id, -1)
    assert [w.id for w in lay.widgets] == [a.id, c.id, b.id]
    lay.move(c.id, -10)  # borné
    assert lay.widgets[0].id == c.id
    lay.toggle_size(b.id)
    assert lay.widgets[lay.index_of(b.id)].size == "full"
    lay.remove(a.id)
    assert a.id not in [w.id for w in lay.widgets]


def test_rows_pair_half_blocks_and_isolate_full_blocks():
    lay = Layout(widgets=[
        Widget(kind="chart", chart_id="status"), Widget(kind="chart", chart_id="delay_trend"),
        Widget(kind="kpis", kpis=["otd"], size="full"), Widget(kind="chart", chart_id="lead_time")])
    assert [len(r) for r in lay.rows()] == [2, 1, 1]


def test_add_kpis_merges_without_duplicates():
    lay = blank_layout()
    lay.add_kpis(["otd"], "KPI ajoutés")
    lay.add_kpis(["otd", "late_rate"], "KPI ajoutés")
    assert len(lay.widgets) == 1 and lay.widgets[0].kpis == ["otd", "late_rate"]


def test_save_and_reload_roundtrip_and_tolerates_bad_blocks():
    lay = PRESETS["Livraisons & retards"][1]()
    again = load_layout(lay.model_dump_json())
    assert again is not None and [w.id for w in again.widgets] == [w.id for w in lay.widgets]
    # un KPI disparu ne casse pas le tableau : le bloc invalide est ignoré
    raw = lay.model_dump_json().replace('"otd"', '"kpi_disparu"', 1)
    partial = load_layout(raw)
    assert partial is not None and len(partial.widgets) == len(lay.widgets) - 1
    assert load_layout("pas du json") is None
    assert load_layout('{"version": 1}') is None  # ancien format ignoré


def test_kpi_chart_widget_keeps_a_validated_config():
    cfg = DashboardConfig(title="x", kpis=["late_rate"], dimension="supplier_name")
    w = Widget(kind="kpi_chart", config=cfg, size="full")
    assert Widget.model_validate_json(w.model_dump_json()).config.dimension == "supplier_name"
    with pytest.raises(ValidationError):
        DashboardConfig(title="x", kpis=["late_rate"], dimension="colonne_libre")


# ------------------------------------------------------------------ recommandation de KPI
def test_recommender_explains_with_computed_numbers(synth_df, settings):
    sugs = recommend_kpis(synth_df, settings, limit=10)
    assert sugs, "le jeu synthétique contient des retards : au moins un KPI pertinent"
    assert all(s.reason and s.priority in (1, 2, 3) for s in sugs)
    assert [s.priority for s in sugs] == sorted(s.priority for s in sugs)
    for s in sugs:
        assert s.kpi_id in CATALOG or s.proposal is not None


def test_recommender_excludes_kpis_already_shown(synth_df, settings):
    first = recommend_kpis(synth_df, settings, limit=20, with_proposals=False)
    shown = {s.kpi_id for s in first}
    again = recommend_kpis(synth_df, settings, exclude=shown, limit=20, with_proposals=False)
    assert not ({s.kpi_id for s in again} & shown)


def test_new_kpi_candidates_are_never_active_before_validation(synth_df, settings):
    for s in recommend_kpis(synth_df, settings, limit=20):
        if s.proposal is not None:
            assert s.kpi_id is None and s.proposal.id not in CATALOG
            assert "validation humaine" in s.proposal.status


def test_recommender_handles_empty_data(synth_df, settings):
    assert recommend_kpis(synth_df.iloc[0:0], settings) == []
