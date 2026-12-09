"""Détection d'anomalies, causes racines, simulation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.anomaly_detection import detect_anomalies, iqr_bounds
from src.analytics.root_cause import DISCLAIMER, _two_prop_p, delay_reasons, root_cause_table
from src.analytics.simulation import simulate_supplier_delay
from tests.conftest import build


def test_iqr_bounds():
    lo, hi = iqr_bounds(pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 1.5)
    assert lo == pytest.approx(-3.5)
    assert hi == pytest.approx(14.5)


def test_inconsistent_dates_detected():
    csv = ("order_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,status\n"
           "P1,A,2026-03-01,2026-02-01,,10,open\n"
           "P2,A,2026-03-01,2026-04-01,2026-02-20,10,closed\n")
    a = detect_anomalies(build(csv))
    assert set(a.loc[a["type"] == "DATE_INCOHERENTE", "entity"]) == {"P1", "P2"}


def test_quantity_gap_detected_with_explanation():
    csv = ("order_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,qty_received,status\n"
           "P1,A,2026-01-01,2026-01-31,2026-01-30,100,40,closed\n"
           "P2,A,2026-01-01,2026-01-31,2026-01-30,100,98,closed\n")
    a = detect_anomalies(build(csv))
    gap = a[a["type"] == "ECART_QUANTITE"]
    assert list(gap["entity"]) == ["P1"]
    assert "sous-livraison" in gap.iloc[0]["detail"] and gap.iloc[0]["severity"] == "élevé"
    assert gap.iloc[0]["method"] and gap.iloc[0]["evidence"]


def test_missing_confirmation_detected_only_when_old_enough():
    csv = ("order_id,supplier_name,order_date,promised_date,qty_ordered,status,confirmation_date\n"
           "P1,A,2026-06-01,2026-07-10,10,open,\n"
           "P2,A,2026-06-28,2026-07-10,10,open,\n"
           "P3,A,2026-06-01,2026-07-10,10,open,2026-06-02\n")
    a = detect_anomalies(build(csv))
    assert list(a.loc[a["type"] == "SANS_CONFIRMATION", "entity"]) == ["P1"]


def test_synthetic_scenarios_are_found(synth_df, settings):
    a = detect_anomalies(synth_df, settings)
    types = set(a["type"])
    assert {"DATE_INCOHERENTE", "DEGRADATION", "RETARDS_REPETITIFS", "SANS_CONFIRMATION", "ECART_QUANTITE"} <= types
    deg = set(a.loc[a["type"] == "DEGRADATION", "entity"])
    assert deg  # au moins une dégradation, chacune avec sa preuve (vérifié ci-dessous)
    assert a["evidence"].notna().all() and a["method"].notna().all()


def test_anomaly_detection_is_deterministic(synth_df, settings):
    pd.testing.assert_frame_equal(detect_anomalies(synth_df, settings), detect_anomalies(synth_df, settings))


def test_isolation_forest_only_when_enough_data(ref_df):
    a = detect_anomalies(ref_df)
    assert "MULTIVARIE" not in set(a["type"])


def test_no_anomaly_on_clean_data():
    csv = ("order_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,qty_received,status,confirmation_date\n"
           "P1,A,2026-01-01,2026-01-31,2026-01-30,10,10,closed,2026-01-02\n")
    assert detect_anomalies(build(csv)).empty


def test_root_cause_is_association_not_cause(synth_df, settings):
    rc = root_cause_table(synth_df, settings)
    assert not rc.empty and {"p_value", "écart_pts", "signal", "n"} <= set(rc.columns)
    assert "ne prouve pas une cause" in DISCLAIMER
    sig = rc[rc["signal"] != "—"]
    assert (sig["n"] >= settings.min_obs).all()
    assert (sig["p_value"] < 0.05).all()


def test_two_proportion_test_sanity():
    assert _two_prop_p(50, 100, 10, 100) < 0.001
    assert _two_prop_p(10, 100, 10, 100) == pytest.approx(1.0)
    assert _two_prop_p(0, 0, 1, 1) == 1.0


def test_delay_reasons_are_declarative(synth_df):
    r = delay_reasons(synth_df)
    assert r["part_%"].sum() == pytest.approx(100.0, abs=0.5)


def test_simulation_shifts_priorities_and_states_limits(synth_df, settings):
    sup = "Fibre Pro"
    sim = simulate_supplier_delay(synth_df, sup, 5, settings)
    assert sim.n_lines > 0 and sim.n_newly_late >= 0
    assert (sim.changes["delta_score"] >= 0).all()
    assert any("impact industriel" in x for x in sim.limits)
    longer = simulate_supplier_delay(synth_df, sup, 20, settings)
    assert longer.changes["delta_score"].sum() >= sim.changes["delta_score"].sum()


def test_simulation_does_not_mutate_data(synth_df, settings):
    before = synth_df.copy(deep=True)
    simulate_supplier_delay(synth_df, "Fibre Pro", 10, settings)
    pd.testing.assert_frame_equal(synth_df, before)




def test_wilson_interval():
    from src.analytics.root_cause import wilson_interval

    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0 and 0 < hi0 < 0.4

