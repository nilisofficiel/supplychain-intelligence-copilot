"""Smoke test de l'interface : chaque page doit se rendre sans exception.

Utilise streamlit.testing (AppTest). Ignoré si Streamlit n'est pas installé.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _page_names() -> list[str]:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return list(at.sidebar.radio(key="page").options)


PAGES = _page_names()


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_copilot_answers_a_question():
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio(key="page").set_value(PAGES[2]).run()
    at.chat_input[0].set_value("Analyse les retards par fournisseur").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.chat_message) >= 2
