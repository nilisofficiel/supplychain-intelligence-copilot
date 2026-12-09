"""Scoring fournisseurs / commandes : explicabilité, lissage, déterminisme, priorisation."""

from __future__ import annotations

import pytest

from src.analytics.order_scoring import score_orders
from src.analytics.supplier_scoring import score_group, score_suppliers
from src.config import Settings, confidence_level, risk_level
from tests.conftest import build


def test_risk_level_thresholds():
    assert risk_level(0) == "faible" and risk_level(29.9) == "faible"
    assert risk_level(30) == "modéré" and risk_level(49.9) == "modéré"
    assert risk_level(50) == "élevé" and risk_level(69.9) == "élevé"
    assert risk_level(70) == "critique" and risk_level(100) == "critique"
    assert risk_level(None) == "indéterminé"


def test_confidence_depends_on_sample_size():
    assert confidence_level(2) == "faible" and confidence_level(8) == "moyenne" and confidence_level(40) == "haute"


def test_weights_are_normalised_and_match_cdc():
    s = Settings()
    w = s.supplier_weights()
    assert sum(w.values()) == pytest.approx(1.0)
    assert (w["history"], w["frequency"], w["open"], w["confirm"]) == (0.40, 0.25, 0.20, 0.15)


def test_score_is_sum_of_weighted_factors(ref_df, settings):
    g = ref_df[ref_df["supplier_name"] == "A"]
    sc = score_group(g, settings, prior=None)
    w = settings.supplier_weights()
    assert sc["raw_score"] == pytest.approx(sum(sc["factors"][k] * w[k] for k in w))
    assert 0 <= sc["raw_score"] <= 100


def test_supplier_with_one_order_is_not_ranked_as_reliable_as_a_large_history(synth_df, settings):
    sc = score_suppliers(synth_df, settings).set_index("supplier_name")
    tiny = sc.loc["Startup Photonix"]
    assert tiny["n_obs"] < settings.min_obs
    assert tiny["confidence"] == "faible"
    assert tiny["risk_score"] < tiny["raw_score"] or tiny["raw_score"] < 40  # ramené vers la moyenne du portefeuille
    assert "Historique faible" in tiny["note"]
    assert tiny["risk_score"] > sc["risk_score"].min()  # jamais « aussi fiable » que les meilleurs


def test_shrinkage_pulls_small_samples_toward_portfolio_mean():
    csv = "order_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,qty_received,status\n"
    rows = [f"G{i},Good,2026-01-01,2026-01-31,2026-01-30,1,1,closed\n" for i in range(20)]
    rows += ["X1,New,2026-01-01,2026-01-31,2026-03-01,1,1,closed\n"]  # une seule commande, très en retard
    df = build(csv + "".join(rows))
    sc = score_suppliers(df).set_index("supplier_name")
    assert sc.loc["New", "raw_score"] > sc.loc["New", "risk_score"] > sc.loc["Good", "risk_score"]


def test_scores_are_deterministic(synth_df, settings):
    a = score_suppliers(synth_df, settings)
    b = score_suppliers(synth_df, settings)
    assert a.equals(b)
    assert score_orders(synth_df, settings).drop(columns=["factors"]).equals(
        score_orders(synth_df, settings).drop(columns=["factors"]))


def test_ranking_is_explainable(synth_df, settings):
    sc = score_suppliers(synth_df, settings)
    assert sc["drivers"].str.len().gt(0).all()
    assert {"f_history", "f_frequency", "f_open", "f_confirm", "n_obs", "confidence"} <= set(sc.columns)
    assert sc["risk_score"].is_monotonic_decreasing


def test_critical_overdue_order_is_critical_priority(ref_df, settings):
    o = score_orders(ref_df, settings)
    po6 = o[o["order_id"] == "PO6"].iloc[0]
    assert po6["priority"] == "critique"  # criticité A + retard + sans confirmation
    assert po6["overdue_days"] == 20
    assert "règle" in po6["drivers"]


def test_priority_not_only_score_unconfirmed_due_soon_is_raised():
    csv = ("order_id,supplier_name,order_date,promised_date,qty_ordered,status,confirmation_date,criticality\n"
           "P1,A,2026-06-01,2026-07-01,10,open,,C\n"
           "P2,A,2026-06-01,2026-07-20,10,open,2026-06-02,C\n")
    df = build(csv)
    o = score_orders(df).set_index("order_id")
    assert o.loc["P1", "priority"] in ("élevé", "critique")
    assert o.loc["P2", "priority"] in ("faible", "modéré")


def test_order_scores_only_cover_open_orders(ref_df, settings):
    o = score_orders(ref_df, settings)
    assert set(o["order_id"]) == {"PO6", "PO7"}
    assert list(o["rank"]) == [1, 2]


def test_missing_information_is_flagged():
    csv = "order_id,supplier_name,order_date,promised_date,qty_ordered,status\nP1,A,2026-06-01,2026-06-10,10,open\n"
    o = score_orders(build(csv))
    assert "criticité" in o.iloc[0]["missing_info"]

