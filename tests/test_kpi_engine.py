"""Formules de KPI, exclusions et cas limites (valeurs de référence calculées à la main).

Fournisseur A, au 2026-06-30 :
- évaluables : PO1..PO6 (6) ; PO7 non échue, PO8 annulée, PO9 retard imputé au transporteur → exclues (3)
- à l'heure : PO1, PO3, PO5 (3) ; en retard : PO2 (+5 j), PO4 (+9 j), PO6 ouverte échue (+20 j)
"""

from __future__ import annotations

import pytest

from src.analytics.kpi_engine import CATALOG, DIMENSIONS, catalog_table, compute_by, compute_kpi
from src.config import Settings
from tests.conftest import build


def kpi(df, k, **kw):
    return compute_kpi(df[df["supplier_name"] == "A"], k, **kw)


def test_otd_matches_reference(ref_df):
    r = kpi(ref_df, "otd")
    assert r.value == pytest.approx(50.0)
    assert r.n_obs == 6
    assert r.n_excluded == 3


def test_late_rate_and_count(ref_df):
    assert kpi(ref_df, "late_rate").value == pytest.approx(50.0)
    assert kpi(ref_df, "late_count").value == 3


def test_otd_plus_late_rate_is_100(ref_df):
    assert kpi(ref_df, "otd").value + kpi(ref_df, "late_rate").value == pytest.approx(100.0)


def test_average_delay_only_on_late_lines(ref_df):
    r = kpi(ref_df, "avg_delay", settings=Settings(min_obs=1))
    assert r.value == pytest.approx((5 + 9 + 20) / 3)
    assert r.n_obs == 3


def test_not_yet_due_is_not_late(ref_df):
    row = ref_df[ref_df["order_id"] == "PO7"].iloc[0]
    assert not row["is_late"] and not row["evaluable"]


def test_open_overdue_without_actual_date_is_never_a_success(ref_df):
    row = ref_df[ref_df["order_id"] == "PO6"].iloc[0]
    assert row["is_late"] and not row["is_on_time"]
    assert row["delay_days"] == 20


def test_cancelled_excluded_from_delivery_kpis(ref_df):
    row = ref_df[ref_df["order_id"] == "PO8"].iloc[0]
    assert row["is_cancelled"] and not row["evaluable"]


def test_non_supplier_delay_is_excluded_not_counted_late(ref_df):
    row = ref_df[ref_df["order_id"] == "PO9"].iloc[0]
    assert not row["supplier_attributable"] and not row["evaluable"] and not row["is_late"]


def test_tolerance_changes_classification():
    df = build(tolerance_days=5)
    # PO2 (+5 j) devient à l'heure avec 5 j de tolérance ; PO4 (+9) reste en retard
    a = df[df["supplier_name"] == "A"]
    assert bool(a[a["order_id"] == "PO2"]["is_on_time"].iloc[0])
    assert bool(a[a["order_id"] == "PO4"]["is_late"].iloc[0])


def test_complete_rate_ignores_non_attributable_and_unknown_qty(ref_df):
    r = kpi(ref_df, "complete_rate")
    assert r.n_obs == 5  # PO1..PO5 (PO9 non imputable, PO6 sans réception)
    assert r.value == pytest.approx(80.0)  # PO3 partielle (5/10)


def test_partial_rate(ref_df):
    r = kpi(ref_df, "partial_rate")
    assert r.value == pytest.approx(1 / 6 * 100)  # PO3 parmi PO1..PO5 + PO9


def test_average_lead_time(ref_df):
    r = kpi(ref_df, "avg_lead_time")
    assert r.value == pytest.approx((30 + 35 + 31 + 39 + 29 + 40) / 6, abs=1.0)


def test_insufficient_data_blocks_the_calculation(ref_df):
    b = compute_kpi(ref_df[ref_df["supplier_name"] == "B"], "otd")
    assert b.n_obs == 1
    assert b.value is None and b.raw_value == 0.0
    assert b.sufficient is False and "insuffisantes" in b.note


def test_min_obs_is_configurable(ref_df, settings):
    s = settings.model_copy(update={"min_obs": 1})
    assert compute_kpi(ref_df[ref_df["supplier_name"] == "B"], "otd", s).value == 0.0


def test_counts_distinguish_orders_and_lines():
    csv = ("order_id,line_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,qty_received,status\n"
           "P1,1,A,2026-01-01,2026-01-31,2026-01-30,1,1,closed\n"
           "P1,2,A,2026-01-01,2026-01-31,2026-02-10,1,1,closed\n"
           "P2,1,A,2026-01-01,2026-01-31,2026-01-31,1,1,closed\n")
    df = build(csv, min_obs=1)
    assert compute_kpi(df, "otd", Settings(min_obs=1), granularity="line").value == pytest.approx(2 / 3 * 100)
    assert compute_kpi(df, "otd", Settings(min_obs=1), granularity="order").value == pytest.approx(50.0)  # P1 tardive dès qu'une ligne l'est
    assert compute_kpi(df, "n_orders").value == 2


def test_open_and_overdue_orders(ref_df):
    assert kpi(ref_df, "open_orders").value == 2
    assert kpi(ref_df, "overdue_orders").value == 1
    assert kpi(ref_df, "unconfirmed_orders").value == 1  # PO6 (PO7 est confirmée)


def test_overdue_value_uses_remaining_quantity(ref_df):
    assert kpi(ref_df, "overdue_value").value == pytest.approx(20.0)  # 10 × 2 €


def test_unavailable_kpi_when_field_missing():
    csv = ("order_id,supplier_name,order_date,promised_date,qty_ordered\nP1,A,2026-01-01,2026-01-31,1\n")
    df = build(csv)
    r = compute_kpi(df, "otd")
    assert r.available is False and "manquants" in r.note
    assert compute_kpi(df, "overdue_value").available is False


def test_kpis_are_deterministic(ref_df):
    a = [compute_kpi(ref_df, k).value for k in CATALOG]
    b = [compute_kpi(ref_df, k).value for k in CATALOG]
    assert a == b


def test_compute_by_dimension_and_min_orders(ref_df):
    t = compute_by(ref_df, "otd", "supplier_name")
    assert set(t["supplier_name"]) == {"A", "B"}
    assert t.loc[t["supplier_name"] == "B", "sufficient"].iloc[0] == False  # noqa: E712
    t2 = compute_by(ref_df, "otd", "supplier_name", min_orders=3)
    assert list(t2["supplier_name"]) == ["A"]


def test_every_kpi_is_documented():
    for k in CATALOG.values():
        assert k.definition and k.formula and k.limits and k.exclusions and k.fields is not None, k.id
    assert len(catalog_table()) == len(CATALOG)
    assert {"supplier_name", "category", "promised_month"} <= set(DIMENSIONS)


def test_reliability_index_documented_formula(ref_df):
    r = kpi(ref_df, "reliability_index")
    # 50 % OTD(50) + 30 % complete(80) + 20 % (1 - 11.33/14) * 100
    expected = 0.5 * 50 + 0.3 * 80 + 0.2 * (1 - (34 / 3) / 14) * 100
    assert r.value == pytest.approx(expected)

