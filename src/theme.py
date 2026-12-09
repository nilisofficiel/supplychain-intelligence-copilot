"""Thème visuel : une seule feuille de style pour toute l'application (aucune logique métier).

Palette inspirée de l'identité Cailabs (orange du logo, bleu nuit, fonds clairs chauds). Les valeurs sont
centralisées ici et dans .streamlit/config.toml : à ajuster si une charte officielle est fournie.
"""

from __future__ import annotations

import streamlit as st

ORANGE = "#E25303"
NAVY = "#0F1B2D"
NAVY_2 = "#24395C"
BG = "#FAF7F4"
SIDEBAR_BG = "#F3EEE8"
BORDER = "#E8E0D6"

CSS = f"""
<style>
/* ---------- structure générale ---------- */
.stApp {{background: {BG};}}
.block-container {{padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1420px;}}
h1 {{font-size: 1.85rem !important; font-weight: 750 !important; letter-spacing: -0.015em; color: {NAVY};}}
h2, h3 {{letter-spacing: -0.01em; color: {NAVY};}}
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], footer {{display: none !important;}}
[data-testid="stHeader"] {{background: transparent;}}

/* ---------- cartes (conteneurs avec bordure) ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 14px !important; border-color: {BORDER} !important; background: #ffffff;
  box-shadow: 0 1px 2px rgba(15,27,45,.05), 0 4px 14px rgba(15,27,45,.04);
}}
[data-testid="stMetric"] {{padding: 2px 0;}}
[data-testid="stMetricLabel"] p {{white-space: normal !important; font-size: .83rem !important; color: #5f6b7a !important;
  line-height: 1.2;}}
[data-testid="stMetricValue"] {{font-size: 1.75rem !important; font-weight: 750 !important; color: {NAVY};}}

/* ---------- en-têtes de page ---------- */
.page-sub {{color: #5f6b7a; font-size: 1rem; margin: -.55rem 0 1.1rem 0;}}
.hero {{background: linear-gradient(135deg, {NAVY} 0%, {NAVY_2} 100%); color: #fff; border-radius: 18px;
  padding: 26px 30px; margin-bottom: 16px; border-bottom: 5px solid {ORANGE};}}
.hero h1 {{color: #fff !important; margin: 0 0 .25rem 0; font-size: 1.9rem !important;}}
.hero p {{color: #e6ebf3; margin: .2rem 0 0 0; font-size: 1.04rem; max-width: 880px;}}
.section-title {{font-size: 1.12rem; font-weight: 700; color: {NAVY}; margin: 1.1rem 0 .15rem 0;
  padding-left: 10px; border-left: 4px solid {ORANGE};}}
.section-sub {{color: #6f7a88; font-size: .9rem; margin: 0 0 .6rem 10px;}}

/* ---------- pastilles / badges ---------- */
.chip {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .76rem; font-weight: 650;
  background: #FDEBDD; color: #A83F00; margin-right: 6px;}}
.chip.warn {{background: #fff1e0; color: #8a4b00;}}
.chip.ok {{background: #e4f5ea; color: #1b6b3a;}}
.chip.bad {{background: #fde7e4; color: #9b2c1f;}}
.poc-banner {{background: #FFF4E8; border: 1px solid #F3D2AE; border-radius: 10px; padding: 7px 14px;
  font-size: .84rem; color: #7a4a00; margin-bottom: .8rem;}}
.step-num {{display: inline-flex; width: 28px; height: 28px; border-radius: 50%; background: {ORANGE}; color: #fff;
  align-items: center; justify-content: center; font-weight: 700; margin-right: 8px;}}
.legend-row span {{display: inline-block; margin-right: 14px; font-size: .88rem;}}
.dot {{display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px;}}

/* ---------- barre latérale ---------- */
[data-testid="stSidebar"] {{background: {SIDEBAR_BG}; border-right: 1px solid #E6DDD2;}}
[data-testid="stSidebar"] .block-container {{padding-top: 1rem;}}
.brand {{font-size: 1.15rem; font-weight: 800; color: {NAVY}; margin-bottom: 0;}}
.brand-sub {{font-size: .78rem; color: #6f7a88; margin-bottom: .6rem;}}
[data-testid="stSidebar"] div[role="radiogroup"] label {{padding: 5px 8px; border-radius: 8px;}}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{background: #EADFD3;}}
[data-testid="stSidebar"] div[role="radiogroup"] label p {{font-size: .95rem !important;}}
[data-testid="stSidebar"] div[role="radiogroup"] label small p {{font-size: .75rem !important; color: #7d8794 !important;}}
.ds-card {{background: #fff; border: 1px solid #E6DDD2; border-left: 4px solid {ORANGE}; border-radius: 10px;
  padding: 8px 12px; font-size: .84rem;}}

/* ---------- barre de question à l'IA ---------- */
.ask-title {{font-size: 1.05rem; font-weight: 700; color: {NAVY}; margin: 0;}}
.ask-sub {{font-size: .88rem; color: #6f7a88; margin: 0 0 .4rem 0;}}
div[data-testid="stForm"] {{border: none; padding: 0;}}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
