"""Jeu de référence minimal, calculé à la main (voir tests/test_kpi_engine.py)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import Settings
from src.data.loader import load_bytes
from src.data.processor import enrich, normalize

AS_OF = pd.Timestamp("2026-06-30")

# Fournisseur A : 9 lignes (6 évaluables), fournisseur B : 1 ligne en retard (n=1 → données insuffisantes)
REFERENCE_CSV = """order_id,supplier_name,order_date,promised_date,actual_delivery_date,qty_ordered,qty_received,unit_price,status,criticality,confirmation_date,delay_attribution
PO1,A,2026-01-01,2026-01-31,2026-01-30,10,10,2,closed,B,2026-01-02,
PO2,A,2026-01-16,2026-02-15,2026-02-20,10,10,2,closed,B,2026-01-17,
PO3,A,2026-01-30,2026-03-01,2026-03-01,10,5,2,closed,B,2026-01-31,
PO4,A,2026-03-02,2026-04-01,2026-04-10,10,10,2,closed,A,2026-03-03,
PO5,A,2026-04-01,2026-05-01,2026-04-30,10,10,2,closed,C,2026-04-02,
PO6,A,2026-05-11,2026-06-10,,10,,2,open,A,,
PO7,A,2026-06-15,2026-07-15,,10,,2,open,B,2026-06-16,
PO8,A,2026-04-05,2026-05-05,,10,,2,cancelled,B,,
PO9,A,2026-04-10,2026-05-10,2026-05-20,10,10,2,closed,B,2026-04-11,Transporteur
PO10,B,2026-04-01,2026-05-01,2026-05-11,5,5,10,closed,B,2026-04-02,
"""


def build(csv: str = REFERENCE_CSV, **settings_kw) -> pd.DataFrame:
    lr = load_bytes(csv.encode("utf-8"), "ref.csv")
    df = normalize(lr).df
    return enrich(df, Settings(as_of=AS_OF.date(), **settings_kw))


@pytest.fixture(scope="session")
def ref_df() -> pd.DataFrame:
    return build()


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(as_of=AS_OF.date())


@pytest.fixture(scope="session")
def synth_df() -> pd.DataFrame:
    from src.data.synthetic import generate

    orders, _ = generate()
    csv = orders.to_csv(index=False)
    lr = load_bytes(csv.encode("utf-8"), "synthetic.csv")
    return enrich(normalize(lr).df, Settings())
