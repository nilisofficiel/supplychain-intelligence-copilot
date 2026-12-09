"""Data profiling d'un import (CDC §9.2)."""

from __future__ import annotations

import pandas as pd


def profile(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Une ligne par colonne : type détecté, % manquants, valeurs distinctes, min/max/médiane, extrêmes (IQR)."""
    rows = []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c]
        row = {
            "colonne": c,
            "type": str(s.dtype),
            "manquants_%": round(float(s.isna().mean() * 100), 1),
            "distincts": int(s.nunique(dropna=True)),
            "min": None, "médiane": None, "max": None, "valeurs_extrêmes": 0,
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any():
            x = s.dropna().astype(float)
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            row.update(min=round(float(x.min()), 2), médiane=round(float(x.median()), 2),
                       max=round(float(x.max()), 2),
                       valeurs_extrêmes=int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0)
        elif pd.api.types.is_datetime64_any_dtype(s) and s.notna().any():
            row.update(min=str(s.min().date()), médiane=str(s.dropna().median().date()), max=str(s.max().date()))
        rows.append(row)
    return pd.DataFrame(rows)


def distribution(df: pd.DataFrame, column: str, top: int = 10) -> pd.DataFrame:
    vc = df[column].value_counts(dropna=False).head(top)
    return vc.rename_axis(column).reset_index(name="n")
