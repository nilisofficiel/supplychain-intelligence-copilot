"""Modèle de tableau de bord personnalisable : une liste de blocs (« widgets ») que l'utilisateur choisit, ordonne,
modifie et enregistre. Aucune règle métier ici : un bloc ne fait que DÉSIGNER un calcul du moteur
(KPI du catalogue, graphique prêt à l'emploi, configuration validée ou plan d'analyse de l'IA).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.ai.plan import AnalysisPlan, DashboardConfig, PeriodSpec
from src.analytics.kpi_engine import CATALOG

WidgetKind = Literal["kpis", "chart", "kpi_chart", "table", "ai"]
Size = Literal["half", "full"]

# Graphiques et tableaux « prêts à l'emploi » (le rendu est fait par l'application à partir du moteur)
CHARTS: dict[str, str] = {
    "deliveries_month": "Livraisons à l'heure / en retard par mois",
    "status": "Répartition des commandes par statut",
    "supplier_risk": "Fournisseurs les plus à risque",
    "supplier_map": "Carte des fournisseurs (retards vs fréquence)",
    "delay_trend": "Évolution des retards",
    "lead_time": "Distribution des délais de livraison",
}
TABLES: dict[str, str] = {
    "orders_priority": "Commandes à traiter en priorité",
    "suppliers": "Classement des fournisseurs (risque)",
    "anomalies": "Signaux d'anomalie majeurs",
}
PERIODS: dict[str, PeriodSpec] = {
    "Toute la période": PeriodSpec(kind="all"),
    "3 derniers mois": PeriodSpec(kind="last_months", n=3),
    "6 derniers mois": PeriodSpec(kind="last_months", n=6),
    "Trimestre en cours": PeriodSpec(kind="current_quarter"),
    "Trimestre précédent": PeriodSpec(kind="previous_quarter"),
    "Année en cours": PeriodSpec(kind="current_year"),
}


def new_id() -> str:
    return uuid.uuid4().hex[:8]


class Widget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=new_id)
    kind: WidgetKind
    title: str = ""
    size: Size = "half"
    kpis: list[str] = Field(default_factory=list)
    chart_id: str | None = None
    table_id: str | None = None
    config: DashboardConfig | None = None
    plan: AnalysisPlan | None = None

    @field_validator("kpis")
    @classmethod
    def _kpis_ok(cls, v: list[str]) -> list[str]:
        unknown = [k for k in v if k not in CATALOG]
        if unknown:
            raise ValueError(f"KPI inconnus : {unknown}")
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _consistent(self) -> Widget:
        if self.kind == "kpis" and not self.kpis:
            raise ValueError("Un bloc d'indicateurs doit contenir au moins un KPI.")
        if self.kind == "chart" and self.chart_id not in CHARTS:
            raise ValueError("Graphique inconnu.")
        if self.kind == "table" and self.table_id not in TABLES:
            raise ValueError("Tableau inconnu.")
        if self.kind == "kpi_chart" and self.config is None:
            raise ValueError("Configuration manquante.")
        if self.kind == "ai" and self.plan is None:
            raise ValueError("Plan d'analyse manquant.")
        if not self.title:
            self.title = self.default_title()
        return self

    def default_title(self) -> str:
        if self.kind == "chart":
            return CHARTS.get(self.chart_id or "", "Graphique")
        if self.kind == "table":
            return TABLES.get(self.table_id or "", "Tableau")
        if self.kind == "kpi_chart" and self.config is not None:
            return self.config.title
        if self.kind == "ai" and self.plan is not None:
            return self.plan.question[:60] or "Analyse"
        return "Indicateurs clés"


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 2
    name: str = "Mon tableau de bord"
    widgets: list[Widget] = Field(default_factory=list)

    # ---- opérations (utilisées par l'interface)
    def index_of(self, wid: str) -> int:
        return next(i for i, w in enumerate(self.widgets) if w.id == wid)

    def add(self, widget: Widget, top: bool = False) -> None:
        if top:
            self.widgets.insert(0, widget)
        else:
            self.widgets.append(widget)

    def remove(self, wid: str) -> None:
        self.widgets = [w for w in self.widgets if w.id != wid]

    def move(self, wid: str, delta: int) -> None:
        i = self.index_of(wid)
        j = min(max(i + delta, 0), len(self.widgets) - 1)
        self.widgets.insert(j, self.widgets.pop(i))

    def toggle_size(self, wid: str) -> None:
        w = self.widgets[self.index_of(wid)]
        w.size = "full" if w.size == "half" else "half"

    def used_kpis(self) -> set[str]:
        used: set[str] = set()
        for w in self.widgets:
            used |= set(w.kpis)
            if w.config is not None:
                used |= set(w.config.kpis)
        return used

    def add_kpis(self, kpi_ids: list[str], title: str = "KPI ajoutés") -> None:
        """Ajoute des KPI au bloc « KPI ajoutés » (créé si besoin), sans doublon."""
        block = next((w for w in self.widgets if w.kind == "kpis" and w.title == title), None)
        if block is None:
            self.add(Widget(kind="kpis", title=title, size="full", kpis=list(kpi_ids)), top=True)
        else:
            block.kpis = list(dict.fromkeys([*block.kpis, *kpi_ids]))

    def rows(self) -> list[list[Widget]]:
        """Regroupe les blocs en lignes : un bloc « full » seul, deux « half » côte à côte."""
        rows: list[list[Widget]] = []
        buf: list[Widget] = []
        for w in self.widgets:
            if w.size == "full":
                if buf:
                    rows.append(buf)
                    buf = []
                rows.append([w])
            else:
                buf.append(w)
                if len(buf) == 2:
                    rows.append(buf)
                    buf = []
        if buf:
            rows.append(buf)
        return rows


def load_layout(raw: str) -> Layout | None:
    """Charge un tableau de bord enregistré ; ignore les blocs devenus invalides (KPI absent, etc.)."""
    import json

    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != 2:
        return None
    ok: list[Widget] = []
    for w in data.get("widgets", []):
        try:
            ok.append(Widget.model_validate(w))
        except ValidationError:
            continue
    try:
        return Layout(name=str(data.get("name", "Tableau de bord")), widgets=ok)
    except ValidationError:
        return None


# --------------------------------------------------------------------------- modèles prêts à l'emploi
def _cfg(title: str, kpis: list[str], dim: str | None, chart: str = "bar", top_n: int | None = None,
         period: PeriodSpec | None = None, min_orders: int | None = None) -> DashboardConfig:
    return DashboardConfig(title=title, kpis=kpis, dimension=dim, chart_type=chart, top_n=top_n,  # type: ignore[arg-type]
                           period=period or PeriodSpec(), min_orders=min_orders)


def _overview() -> Layout:
    return Layout(name="Vue d'ensemble", widgets=[
        Widget(kind="kpis", title="Où en est-on ?", size="full",
               kpis=["open_orders", "overdue_orders", "due_soon_orders", "unconfirmed_orders"]),
        Widget(kind="kpis", title="Fiabilité des livraisons", size="full",
               kpis=["otd", "complete_rate", "recurrent_delay_suppliers", "overdue_value"]),
        Widget(kind="chart", chart_id="deliveries_month"),
        Widget(kind="chart", chart_id="status"),
        Widget(kind="chart", chart_id="supplier_risk"),
        Widget(kind="chart", chart_id="delay_trend"),
        Widget(kind="table", table_id="orders_priority", size="full"),
    ])


def _deliveries() -> Layout:
    return Layout(name="Livraisons & retards", widgets=[
        Widget(kind="kpis", title="Performance de livraison", size="full",
               kpis=["otd", "late_rate", "avg_delay", "avg_lead_time"]),
        Widget(kind="chart", chart_id="deliveries_month", size="full"),
        Widget(kind="kpi_chart", config=_cfg("Taux de retard par fournisseur", ["late_rate"], "supplier_name", "bar", 10)),
        Widget(kind="kpi_chart", config=_cfg("Taux de retard par catégorie", ["late_rate"], "category", "bar")),
        Widget(kind="chart", chart_id="lead_time"),
        Widget(kind="chart", chart_id="delay_trend"),
    ])


def _risk() -> Layout:
    return Layout(name="Risque fournisseurs", widgets=[
        Widget(kind="kpis", title="Risque en un coup d'œil", size="full",
               kpis=["supplier_risk_score", "high_risk_orders", "at_risk_value", "recurrent_delay_suppliers"]),
        Widget(kind="chart", chart_id="supplier_risk"),
        Widget(kind="chart", chart_id="supplier_map"),
        Widget(kind="table", table_id="suppliers", size="full"),
        Widget(kind="table", table_id="anomalies", size="full"),
    ])


def _orders() -> Layout:
    return Layout(name="Commandes à traiter", widgets=[
        Widget(kind="kpis", title="Commandes à surveiller", size="full",
               kpis=["overdue_orders", "due_soon_orders", "unconfirmed_orders", "blocked_rate"]),
        Widget(kind="table", table_id="orders_priority", size="full"),
        Widget(kind="kpi_chart", config=_cfg("Commandes en retard par fournisseur", ["overdue_orders"], "supplier_name", "bar", 10)),
        Widget(kind="kpi_chart", config=_cfg("Commandes sans confirmation par fournisseur", ["unconfirmed_orders"],
                                             "supplier_name", "bar", 10)),
    ])


PRESETS: dict[str, tuple[str, Callable[[], Layout]]] = {
    "Vue d'ensemble": ("L'essentiel de la supply chain en un écran.", _overview),
    "Livraisons & retards": ("Qui livre à l'heure ? Où sont les retards ?", _deliveries),
    "Risque fournisseurs": ("Les fournisseurs à surveiller et les signaux d'alerte.", _risk),
    "Commandes à traiter": ("Les commandes à relancer en priorité.", _orders),
}


def blank_layout(name: str = "Nouveau tableau de bord") -> Layout:
    return Layout(name=name, widgets=[])
