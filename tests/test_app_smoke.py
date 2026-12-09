"""Smoke test de l'interface : chaque page doit se rendre sans exception, et les parcours clés fonctionnent.

Utilise streamlit.testing (AppTest). Ignoré si Streamlit n'est pas installé.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.views import nav  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _app(page: str = nav.HOME) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    if page != nav.HOME:
        at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("page", nav.PAGES)
def test_every_page_renders(page):
    _app(page)


def test_navigation_labels_match_the_sidebar():
    at = _app()
    assert list(at.sidebar.radio(key="page").options) == nav.PAGES


def test_assistant_answers_a_question():
    at = _app(nav.ASSISTANT)
    at.chat_input[0].set_value("Analyse les retards par fournisseur").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.chat_message) >= 2


def test_dashboard_ask_bar_shows_an_answer_that_can_be_pinned():
    at = _app(nav.DASH)
    at.text_input(key="ask_in_dash").set_value("Analyse les retards par fournisseur")
    submit = [b for b in at.button if b.label == "Analyser"]
    assert submit, "bouton Analyser introuvable"
    submit[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "dash_answer" in at.session_state
    n_before = len(at.session_state["dash_layout"].widgets)
    pin = [b for b in at.button if b.key == "pin_btn"]
    assert pin, "la réponse doit pouvoir être épinglée"
    pin[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dash_layout"].widgets) == n_before + 1


@pytest.mark.parametrize("preset", ["Vue d'ensemble", "Livraisons & retards", "Risque fournisseurs", "Commandes à traiter"])
def test_each_preset_dashboard_renders(preset):
    at = _app(nav.DASH)
    at.selectbox(key="dash_choice").set_value(f"preset:{preset}").run()
    assert not at.exception, [e.value for e in at.exception]


def test_customize_mode_renders_every_block_editor():
    at = _app(nav.DASH)
    at.selectbox(key="dash_choice").set_value("preset:Livraisons & retards").run()
    at.toggle(key="dash_edit").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    removes = [b for b in at.button if b.key and b.key.startswith("rm_")]
    assert removes
    n = len(at.session_state["dash_layout"].widgets)
    removes[0].click().run()
    assert len(at.session_state["dash_layout"].widgets) == n - 1


def test_ai_kpi_suggestion_can_be_added():
    at = _app(nav.DASH)
    adds = [b for b in at.button if b.key and b.key.startswith("sug_")]
    if not adds:
        pytest.skip("aucune suggestion pour ce jeu")
    n = len(at.session_state["dash_layout"].widgets)
    adds[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dash_layout"].widgets) >= n


def test_add_a_chart_block_then_save_and_reopen_the_dashboard():
    at = _app(nav.DASH)
    at.toggle(key="dash_edit").set_value(True).run()
    n = len(at.session_state["dash_layout"].widgets)
    at.selectbox(key="add_chart_sel").set_value("lead_time").run()
    at.button(key="add_chart_btn").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dash_layout"].widgets) == n + 1
    at.text_input(key="save_name").set_value("Mon test").run()
    at.button(key="save_btn").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["dash_choice"] == "saved:Mon test"
    at.selectbox(key="dash_choice").set_value("preset:Vue d'ensemble").run()
    at.selectbox(key="dash_choice").set_value("saved:Mon test").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dash_layout"].widgets) == n + 1
