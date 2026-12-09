"""Stockage (actions, historique, isolation) et reporting / exports."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.ai.plan import PeriodSpec
from src.ai.recommendations import generate_recommendations
from src.reporting.report_generator import DISCLAIMER, build_report, to_csv_files, to_excel, to_pdf
from src.storage import Store, dumps


# ------------------------------------------------------------------ storage
def test_action_lifecycle_and_history():
    s = Store(":memory:", "u1")
    assert s.add_action("r1", "{}", "Contacter X", "PO1", "élevé") is True
    assert s.add_action("r1", "{}", "Contacter X", "PO1", "élevé") is False  # pas de doublon
    s.update_action("r1", status="Validée", owner="Marie", comment="OK pour relance")
    s.update_action("r1", status="Résolue")
    a = s.list_actions()[0]
    assert a["status"] == "Résolue" and a["owner"] == "Marie" and a["closed_at"]
    fields = [h["field"] for h in s.action_history("r1")]
    assert fields[0] == "création" and {"status", "owner", "comment"} <= set(fields)


def test_rejection_requires_a_reason():
    s = Store(":memory:")
    s.add_action("r1", "{}", "t", "e", "faible")
    with pytest.raises(ValueError, match="motif"):
        s.update_action("r1", status="Rejetée")
    s.update_action("r1", status="Rejetée", rejection_reason="Déjà traité")
    assert s.list_actions()[0]["rejection_reason"] == "Déjà traité"
    with pytest.raises(ValueError):
        s.update_action("r1", status="Inconnu")
    with pytest.raises(KeyError):
        s.update_action("zzz", status="Validée")


def test_followed_rate():
    s = Store(":memory:")
    assert s.followed_rate() == (None, 0)
    for i, st in enumerate(["Validée", "Résolue", "Rejetée", "À examiner"]):
        s.add_action(f"r{i}", "{}", "t", "e", "élevé")
        if st != "À examiner":
            s.update_action(f"r{i}", status=st, rejection_reason="x" if st == "Rejetée" else None)
    rate, n = s.followed_rate()
    assert n == 3 and rate == pytest.approx(2 / 3 * 100)


def test_sessions_are_isolated(tmp_path):
    path = str(tmp_path / "db.sqlite")
    a, b = Store(path, "alice"), Store(path, "bob")
    a.save_dashboard("Mon dashboard", dumps({"kpis": ["otd"]}))
    a.add_action("r1", "{}", "t", "e", "élevé")
    a.log_analysis("q", "kpi_query", "{}", "s", "h", "v")
    assert b.list_dashboards() == [] and b.list_actions() == [] and b.list_analyses() == []
    assert len(a.list_dashboards()) == 1


def test_dashboard_save_overwrite_and_delete(tmp_path):
    s = Store(str(tmp_path / "d.sqlite"))
    s.save_dashboard("D", "{}")
    s.save_dashboard("D", '{"v": 2}')
    assert len(s.list_dashboards()) == 1 and s.list_dashboards()[0]["config_json"] == '{"v": 2}'
    with pytest.raises(ValueError):
        s.save_dashboard("  ", "{}")
    s.delete_dashboard("D")
    assert s.list_dashboards() == []


def test_custom_kpi_status_persisted():
    s = Store(":memory:")
    s.save_custom_kpi("k", "{}", "proposé")
    s.save_custom_kpi("k", "{}", "validé")
    assert [r["status"] for r in s.list_custom_kpis()] == ["validé"]
    assert s.list_custom_kpis("proposé") == []


# ------------------------------------------------------------------ report
@pytest.fixture(scope="module")
def report(synth_df):
    return build_report(synth_df, period=PeriodSpec(kind="last_days", n=90))


def test_report_separates_facts_interpretations_and_proposals(report):
    assert report.facts and report.interpretations and report.proposals
    assert not set(report.facts) & set(report.interpretations)
    assert any("validation" in x.lower() or "hypoth" in x.lower() for x in report.limits) or report.limits
    assert report.tables["Fournisseurs"] is not None


def test_report_numbers_match_engine(report, synth_df):
    from src.analytics.kpi_engine import compute_kpi

    otd = next(k for k in report.kpis if k.kpi_id == "otd")
    window = synth_df[(synth_df["promised_date"] > report.as_of - pd.Timedelta(days=90)) &
                      (synth_df["promised_date"] <= report.as_of)]
    assert otd.value == pytest.approx(compute_kpi(window, "otd", source_df=synth_df).value)


def test_excel_export_is_a_valid_workbook(report):
    data = to_excel(report)
    xl = pd.ExcelFile(io.BytesIO(data))
    assert {"Synthèse", "KPI", "Fournisseurs"} <= set(xl.sheet_names)
    syn = xl.parse("Synthèse")
    assert set(syn["Niveau"]) >= {"Faits", "Interprétation", "Proposition", "Avertissement"}


def test_csv_export(report):
    files = to_csv_files(report)
    assert "kpi.csv" in files and "fournisseurs.csv" in files
    assert b"KPI" in files["kpi.csv"]


def test_pdf_export_is_exploitable(report):
    pdf = to_pdf(report)
    assert pdf[:4] == b"%PDF" and len(pdf) > 3000
    assert "validation" in DISCLAIMER


def test_recommendations_unique_ids(synth_df):
    recs = generate_recommendations(synth_df)
    assert len({r.id for r in recs}) == len(recs)
    levels = [r.priority for r in recs]
    order = {"critique": 3, "élevé": 2, "modéré": 1, "faible": 0}
    assert [order[x] for x in levels] == sorted([order[x] for x in levels], reverse=True)
