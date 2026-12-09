"""Page « Assistant IA » : conversation en français, avec suite de questions (« ajoute… », « filtre… »)."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.ai.copilot import EXAMPLES
from src.views.common import Ctx, get_copilot, render_answer, ss

MORE_EXAMPLES = [
    "Compare les performances des fournisseurs sur les deux derniers trimestres",
    "Affiche les fournisseurs dont le taux de retard dépasse 20 %",
    "Quels sont les principaux points de blocage ?",
    "Propose-moi un indicateur pour mesurer les fournisseurs dont les délais deviennent progressivement moins fiables",
    "Quel serait l'impact si un fournisseur livrait cinq jours plus tard que prévu ?",
    "Quels KPI devrions-nous ajouter pour améliorer le pilotage ?",
]


def render(ctx: Ctx) -> None:
    ui.page_header("💬 Assistant IA", "Posez vos questions comme à un collègue. Pour modifier le dernier tableau obtenu, "
                   "écrivez par exemple « ajoute le retard moyen » ou « seulement ce trimestre ».")
    cp = get_copilot(ctx)
    if st.session_state.get("chat_ds") != ctx.ds.key:
        st.session_state.chat = []
        st.session_state.chat_ds = ctx.ds.key
    chat = ss("chat", [])

    if not chat:
        ui.section("Pour essayer", "Cliquez sur une question, ou écrivez la vôtre en bas de l'écran.")
        cols = st.columns(2)
        for i, e in enumerate(EXAMPLES + MORE_EXAMPLES):
            if cols[i % 2].button(e, key=f"ex{i}", width="stretch"):
                st.session_state.pending_q = e
                st.rerun()

    prompt = st.chat_input("Votre question, par exemple : « Analyse les retards par fournisseur »")
    prompt = prompt or st.session_state.pop("pending_q", None)
    if prompt:
        with st.spinner("Analyse en cours…"):
            ans = cp.ask(prompt)
        chat.append({"q": prompt, "a": ans})
    for i, m in enumerate(chat):
        with st.chat_message("user"):
            st.write(m["q"])
        with st.chat_message("assistant"):
            render_answer(m["a"], f"c{i}", ctx.store)
    if chat and st.button("🧹 Nouvelle conversation"):
        st.session_state.chat = []
        cp.dashboard_config = None
        st.rerun()
    if st.session_state.get("llm") is None:
        st.caption("Mode local : analyseur à règles déterministe (aucun appel externe). "
                   "Un LLM peut être activé dans la barre latérale (optionnel).")
    elif cp.last_llm_error:
        st.caption(f"⚠️ LLM indisponible ou sortie rejetée ({cp.last_llm_error}) : retour à l'analyseur local.")
