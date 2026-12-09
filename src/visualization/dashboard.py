"""Visualisations Plotly (aucun calcul métier ici : les figures consomment des tableaux déjà calculés)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {
    "primary": "#1f4e79", "accent": "#e07a1f", "good": "#2e8b57", "warn": "#e0a31f", "bad": "#c0392b",
    "grey": "#8d99a6", "light": "#dfe6ee",
}
LEVEL_COLORS = {"faible": "#2e8b57", "modéré": "#e0a31f", "élevé": "#e07a1f", "critique": "#c0392b",
                "indéterminé": "#8d99a6"}
SEQ = ["#1f4e79", "#e07a1f", "#2e8b57", "#8e44ad", "#c0392b", "#16a085", "#7f8c8d", "#d35400"]


FONT = "Inter, 'Segoe UI', Arial, sans-serif"


def _layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    """Style commun : fond transparent, grille discrète, légende en haut à gauche, titre court en gras."""
    fig.update_layout(
        title={"text": f"<b>{title}</b>" if title else "", "x": 0.0, "xanchor": "left", "y": 0.97,
               "font": {"size": 14, "color": "#1c2733"}},
        height=height, margin={"l": 8, "r": 12, "t": 74 if title else 34, "b": 12},
        template="plotly_white", colorway=SEQ, font={"family": FONT, "size": 12, "color": "#3b4a5a"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0, "title": None,
                "font": {"size": 11}},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "white", "font_size": 12, "bordercolor": "#d5dde6"},
    )
    fig.update_xaxes(showgrid=False, linecolor="#d5dde6", tickcolor="#d5dde6", automargin=True)
    fig.update_yaxes(gridcolor="#eef2f6", zeroline=False, automargin=True)
    try:  # coins arrondis des barres (Plotly >= 6.1)
        fig.update_layout(barcornerradius=4)
    except ValueError:
        pass
    return fig


def empty_figure(message: str = "Aucune donnée à afficher") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 14, "color": PALETTE["grey"]})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, height=260)


def fig_deliveries_by_month(df: pd.DataFrame) -> go.Figure:
    ev = df[df["evaluable"]]
    if ev.empty:
        return empty_figure()
    g = ev.groupby("promised_month").agg(on_time=("is_on_time", "sum"), late=("is_late", "sum")).reset_index()
    g["otd"] = g["on_time"] / (g["on_time"] + g["late"]) * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=g["promised_month"], y=g["on_time"], name="À l'heure", marker_color=PALETTE["good"])
    fig.add_bar(x=g["promised_month"], y=g["late"], name="En retard", marker_color=PALETTE["bad"])
    fig.add_scatter(x=g["promised_month"], y=g["otd"], name="OTD %", mode="lines+markers",
                    line={"color": PALETTE["primary"], "width": 3}, secondary_y=True)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Lignes évaluables", secondary_y=False)
    fig.update_yaxes(title_text="OTD %", range=[0, 100], secondary_y=True)
    return _layout(fig, "Livraisons par mois d'échéance (évaluables)")


def fig_status_donut(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return empty_figure()
    c = df.groupby("status_label")["order_key"].nunique().reset_index(name="commandes")
    colors = {"Ouverte": PALETTE["accent"], "Clôturée": PALETTE["good"], "Annulée": PALETTE["grey"]}
    fig = go.Figure(go.Pie(labels=c["status_label"], values=c["commandes"], hole=0.55,
                           marker={"colors": [colors.get(x, PALETTE["primary"]) for x in c["status_label"]]}))
    return _layout(fig, "Commandes par statut", 340)


def fig_supplier_ranking(sc: pd.DataFrame, top: int = 15) -> go.Figure:
    if sc.empty:
        return empty_figure()
    t = sc.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=t["risk_score"], y=t["supplier_name"], orientation="h",
        marker_color=[LEVEL_COLORS.get(x, PALETTE["grey"]) for x in t["level"]],
        text=[f"{v:.0f} · n={n}" for v, n in zip(t["risk_score"], t["n_obs"], strict=False)], textposition="outside",
        hovertemplate="%{y}<br>Score %{x:.1f}<extra></extra>"))
    fig.update_xaxes(range=[0, 100], title="Supplier Risk Score (0–100, lissé selon n)")
    return _layout(fig, f"Fournisseurs les plus à risque (top {min(top, len(sc))})", max(320, 26 * len(t) + 120))


def fig_supplier_scatter(sc: pd.DataFrame) -> go.Figure:
    if sc.empty:
        return empty_figure()
    fig = go.Figure()
    for lvl, g in sc.groupby("level"):
        fig.add_scatter(x=g["late_rate"], y=g["avg_delay"], mode="markers", name=lvl,
                        marker={"size": (g["n_obs"].clip(lower=3) ** 0.6) * 3, "color": LEVEL_COLORS.get(lvl),
                                "opacity": 0.75, "line": {"width": 1, "color": "white"}},
                        text=g["supplier_name"], hovertemplate="%{text}<br>Retard %{x:.0f}% · %{y:.1f} j<extra></extra>")
    fig.update_xaxes(title="Taux de retard (%)")
    fig.update_yaxes(title="Retard moyen (jours)")
    return _layout(fig, "Carte des fournisseurs (taille = nombre d'observations)")


def fig_delay_trend(df: pd.DataFrame) -> go.Figure:
    ev = df[df["evaluable"]]
    if ev.empty:
        return empty_figure()
    g = ev.groupby("promised_month").agg(late=("is_late", "sum"), n=("is_late", "size"),
                                        delay=("delay_days", lambda s: s[s > 0].mean())).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=g["promised_month"], y=g["late"], name="Retards (nb)", marker_color=PALETTE["bad"], opacity=0.8)
    fig.add_scatter(x=g["promised_month"], y=g["delay"], name="Retard moyen (j)", mode="lines+markers",
                    line={"color": PALETTE["primary"], "width": 3}, secondary_y=True)
    fig.update_yaxes(title_text="Nb de retards", secondary_y=False)
    fig.update_yaxes(title_text="Jours", secondary_y=True)
    return _layout(fig, "Évolution des retards")


def fig_lead_time_hist(df: pd.DataFrame) -> go.Figure:
    x = df.loc[df["has_actual"] & df["lead_time_days"].notna(), "lead_time_days"]
    if x.empty:
        return empty_figure()
    fig = go.Figure(go.Histogram(x=x, nbinsx=30, marker_color=PALETTE["primary"], opacity=0.85))
    fig.add_vline(x=float(x.median()), line_dash="dash", line_color=PALETTE["accent"],
                  annotation_text=f"médiane {x.median():.0f} j")
    fig.update_xaxes(title="Délai commande → réception (jours)")
    fig.update_yaxes(title="Lignes")
    return _layout(fig, "Distribution des délais de livraison")


def fig_kpi(table: pd.DataFrame, dim: str, dim_label: str, kpi_name: str, unit: str, chart: str = "bar",
            prev: pd.DataFrame | None = None, split_by: str | None = None, top_n: int | None = None) -> go.Figure:
    """Graphique d'un KPI ventilé. ``table`` : colonnes dim, value (+ split_by) ; ``prev`` : période précédente."""
    t = table.dropna(subset=["value"])
    if t.empty:
        return empty_figure("Données insuffisantes pour ce KPI sur le périmètre")
    title = f"{kpi_name} par {dim_label.lower()}"
    suffix = {"%": " %", "j": " j"}.get(unit, "")
    if split_by and split_by in t.columns:
        order = t.groupby(dim)["value"].mean().sort_values(ascending=False)
        if top_n:
            order = order.head(top_n)
        fig = go.Figure()
        for i, (lvl, g) in enumerate(t[t[dim].isin(order.index)].groupby(split_by)):
            g = g.set_index(dim).reindex(order.index).reset_index()
            fig.add_bar(x=g[dim], y=g["value"], name=str(lvl), marker_color=SEQ[i % len(SEQ)])
        fig.update_layout(barmode="group")
        return _layout(fig, title + f" (par {split_by.replace('promised_', '')})")
    t = t.sort_values("value", ascending=False) if dim not in ("promised_month", "promised_quarter") else t.sort_values(dim)
    if top_n:
        t = t.head(top_n)
    if chart == "pie":
        fig = go.Figure(go.Pie(labels=t[dim], values=t["value"].clip(lower=0), hole=0.4, textinfo="label+percent"))
        return _layout(fig, title)
    if chart == "line" or (dim in ("promised_month", "promised_quarter") and chart != "bar"):
        fig = go.Figure(go.Scatter(x=t[dim], y=t["value"], mode="lines+markers", name="Période courante",
                                   line={"color": PALETTE["primary"], "width": 3}))
        if prev is not None and not prev.empty:
            p = prev.dropna(subset=["value"]).sort_values(dim)
            fig.add_scatter(x=p[dim], y=p["value"], mode="lines+markers", name="Période précédente",
                            line={"color": PALETTE["grey"], "dash": "dot"})
        return _layout(fig, title)
    fig = go.Figure()
    fig.add_bar(x=t[dim], y=t["value"], name="Période courante", marker_color=PALETTE["primary"],
                text=[f"{v:.1f}{suffix}" if unit in ("%", "j") else f"{v:,.0f}".replace(",", " ") for v in t["value"]],
                textposition="outside", customdata=t.get("n_obs"),
                hovertemplate="%{x}<br>%{y:.2f}<br>n=%{customdata}<extra></extra>")
    if prev is not None and not prev.empty:
        p = prev.set_index(dim).reindex(t[dim])
        fig.add_bar(x=t[dim], y=p["value"].values, name="Période précédente", marker_color=PALETTE["light"],
                    marker_line={"color": PALETTE["grey"], "width": 1})
        fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-35)
    return _layout(fig, title)
