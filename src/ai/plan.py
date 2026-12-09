"""Schémas structurés (Pydantic) : plan d'analyse et configuration de dashboard.

Le LLM (ou l'analyseur à règles) ne produit QUE ces structures ; elles sont validées contre le catalogue de KPI
autorisés avant toute exécution. Aucune requête libre, aucun code utilisateur.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.analytics.kpi_engine import CATALOG, DIMENSIONS

Intent = Literal[
    "kpi_query", "dashboard", "ranking", "order_list", "degradation", "summary", "root_cause", "anomalies",
    "recommendations", "kpi_suggestion", "kpi_advice", "simulation", "ambiguous", "unsupported",
]
ChartType = Literal["bar", "line", "pie", "table"]
PeriodKind = Literal["all", "last_days", "last_months", "last_quarters", "previous_quarter", "current_quarter",
                     "current_month", "previous_month", "current_year"]


class PeriodSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: PeriodKind = "all"
    n: int = Field(default=0, ge=0, le=400)

    def resolve(self, as_of: pd.Timestamp) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str]:
        """Fenêtre (début exclu, fin incluse) sur la DATE PROMISE + libellé."""
        a = as_of.normalize()
        day = pd.Timedelta(days=1)
        if self.kind == "all":
            return None, None, "Toute la période"
        if self.kind == "last_days":
            return a - pd.Timedelta(days=self.n), a, f"{self.n} derniers jours"
        if self.kind == "last_months":
            return a - pd.DateOffset(months=self.n), a, f"{self.n} derniers mois"
        if self.kind == "last_quarters":
            q0 = a.to_period("Q") - (max(self.n, 1) - 1)
            return q0.start_time - day, a.to_period("Q").end_time.normalize(), f"{self.n} derniers trimestres"
        if self.kind == "previous_quarter":
            q = a.to_period("Q") - 1
            return q.start_time - day, q.end_time.normalize(), f"Trimestre précédent ({q})"
        if self.kind == "current_quarter":
            q = a.to_period("Q")
            return q.start_time - day, q.end_time.normalize(), f"Trimestre en cours ({q})"
        if self.kind == "current_month":
            m = a.to_period("M")
            return m.start_time - day, m.end_time.normalize(), f"Mois en cours ({m})"
        if self.kind == "previous_month":
            m = a.to_period("M") - 1
            return m.start_time - day, m.end_time.normalize(), f"Mois précédent ({m})"
        if self.kind == "current_year":
            y = a.to_period("Y")
            return y.start_time - day, a, f"Année {y}"
        return None, None, "Toute la période"

    def previous(self, as_of: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, str] | None:
        start, end, _ = self.resolve(as_of)
        if start is None or end is None:
            return None
        span = end - start
        return start - span, start, "Période précédente (même durée)"


class RowFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    op: Literal["eq", "ne", "in", "contains"] = "eq"
    value: str | list[str]

    @field_validator("field")
    @classmethod
    def _field_ok(cls, v: str) -> str:
        if v not in DIMENSIONS:
            raise ValueError(f"Champ de filtre non autorisé : {v}")
        return v

    def label(self) -> str:
        val = ", ".join(self.value) if isinstance(self.value, list) else self.value
        sym = {"eq": "=", "ne": "≠", "in": "∈", "contains": "contient"}[self.op]
        return f"{DIMENSIONS[self.field]} {sym} {val}"


class Having(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kpi: str
    op: Literal[">", ">=", "<", "<="] = ">"
    value: float

    @field_validator("kpi")
    @classmethod
    def _kpi_ok(cls, v: str) -> str:
        if v not in CATALOG:
            raise ValueError(f"KPI non autorisé : {v}")
        return v

    def label(self) -> str:
        return f"{CATALOG[self.kpi].name} {self.op} {self.value:g}{CATALOG[self.kpi].unit if CATALOG[self.kpi].unit == '%' else ''}"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("kpis", check_fields=False)
    @classmethod
    def _kpis_ok(cls, v: list[str]) -> list[str]:
        unknown = [k for k in v if k not in CATALOG]
        if unknown:
            raise ValueError(f"KPI non autorisés : {unknown}")
        seen: list[str] = []
        for k in v:
            if k not in seen:
                seen.append(k)
        return seen

    @field_validator("dimension", "split_by", check_fields=False)
    @classmethod
    def _dim_ok(cls, v: str | None) -> str | None:
        if v is not None and v not in DIMENSIONS:
            raise ValueError(f"Dimension non autorisée : {v}")
        return v


class DashboardConfig(_Base):
    title: str = "Dashboard"
    kpis: list[str] = Field(default_factory=list)
    dimension: str | None = None
    split_by: str | None = None
    row_filters: list[RowFilter] = Field(default_factory=list)
    having: list[Having] = Field(default_factory=list)
    min_orders: int | None = Field(default=None, ge=1, le=10_000)
    period: PeriodSpec = Field(default_factory=PeriodSpec)
    compare_previous: bool = False
    chart_type: ChartType = "bar"
    granularity: Literal["line", "order"] = "line"
    top_n: int | None = Field(default=None, ge=1, le=100)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def describe(self, as_of: pd.Timestamp | None = None) -> list[str]:
        out = []
        if self.period.kind != "all":
            out.append("Période : " + (self.period.resolve(as_of)[2] if as_of is not None else self.period.kind))
        out += [f"Filtre : {f.label()}" for f in self.row_filters]
        out += [f"Seuil : {h.label()}" for h in self.having]
        if self.min_orders:
            out.append(f"Au moins {self.min_orders} commandes")
        if self.compare_previous:
            out.append("Comparaison avec la période précédente")
        return out


class AnalysisPlan(_Base):
    """Plan d'analyse structuré : seul pont entre le langage naturel et le moteur déterministe."""

    intent: Intent
    question: str = ""
    kpis: list[str] = Field(default_factory=list)
    dimension: str | None = None
    split_by: str | None = None
    row_filters: list[RowFilter] = Field(default_factory=list)
    having: list[Having] = Field(default_factory=list)
    min_orders: int | None = Field(default=None, ge=1, le=10_000)
    period: PeriodSpec = Field(default_factory=PeriodSpec)
    compare_previous: bool = False
    chart_type: ChartType | None = None
    top_n: int | None = Field(default=None, ge=1, le=100)
    supplier: str | None = None
    simulation_days: int | None = Field(default=None, ge=1, le=120)
    topic: str | None = None
    clarification: str | None = None
    unsupported_reason: str | None = None
    source: Literal["rules", "llm"] = "rules"
    notes: list[str] = Field(default_factory=list)

    def to_dashboard(self, title: str | None = None) -> DashboardConfig:
        return DashboardConfig(
            title=title or "Analyse", kpis=list(self.kpis), dimension=self.dimension, split_by=self.split_by,
            row_filters=list(self.row_filters), having=list(self.having), min_orders=self.min_orders,
            period=self.period, compare_previous=self.compare_previous, chart_type=self.chart_type or "bar",
            top_n=self.top_n)
