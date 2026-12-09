"""Page « Tableaux de bord » : choisir un modèle, le personnaliser, l'enregistrer, ou demander une analyse à l'IA."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.ai import dashboard_builder as db
from src.ai.copilot import Copilot, CopilotAnswer
from src.ai.kpi_proposals import activate
from src.ai.kpi_recommender import KPISuggestion, recommend_kpis
from src.ai.plan import DashboardConfig
from src.analytics.kpi_engine import CATALOG, DIMENSIONS, compute_kpi
from src.dashboards import CHARTS, PERIODS, PRESETS, TABLES, Layout, Widget, blank_layout, load_layout
from src.views.common import Ctx, ask_bar, get_copilot, render_answer, render_dashboard
from src.visualization import dashboard as viz

ASK_EXAMPLES = [
    "Quels fournisseurs ont le plus de retards ce trimestre ?",
    "Montre l'évolution du taux de retard par mois",
    "Quelles commandes faut-il relancer ?",
    "Quels KPI devrais-je suivre en plus ?",
]
KIND_LABEL = {"kpis": "Indicateurs", "chart": "Graphique", "kpi_chart": "KPI par dimension", "table": "Tableau",
              "ai": "Analyse de l'IA"}
CHART_TYPES = {"bar": "Barres", "line": "Courbe", "pie": "Camembert"}


# --------------------------------------------------------------------------- état : quel tableau de bord est ouvert ?
def _saved(ctx: Ctx) -> dict[str, Layout]:
    out: dict[str, Layout] = {}
    for row in ctx.store.list_dashboards():
        lay = load_layout(row["config_json"])
        if lay is not None:
            out[row["name"]] = lay
    return out


def _load_choice(choice: str, saved: dict[str, Layout]) -> Layout:
    kind, _, name = choice.partition(":")
    if kind == "preset" and name in PRESETS:
        return PRESETS[name][1]()
    if kind == "saved" and name in saved:
        return saved[name].model_copy(deep=True)
    return blank_layout()


def _choice_label(choice: str) -> str:
    kind, _, name = choice.partition(":")
    return {"preset": f"📋 {name}", "saved": f"⭐ {name}"}.get(kind, "➕ Tableau vierge")


# --------------------------------------------------------------------------- rendu d'un bloc
def _chart_fig(chart_id: str, ctx: Ctx):
    f = ctx.fdf
    return {
        "deliveries_month": lambda: viz.fig_deliveries_by_month(f),
        "status": lambda: viz.fig_status_donut(f),
        "supplier_risk": lambda: viz.fig_supplier_ranking(ctx.suppliers(), 10),
        "supplier_map": lambda: viz.fig_supplier_scatter(ctx.suppliers()),
        "delay_trend": lambda: viz.fig_delay_trend(f),
        "lead_time": lambda: viz.fig_lead_time_hist(f),
    }[chart_id]()


def _table(table_id: str, ctx: Ctx, key: str) -> None:
    if table_id == "orders_priority":
        orders = ctx.orders()
        if orders.empty:
            st.info("Aucune commande ouverte avec les filtres actuels.")
            return
        top = orders[orders["priority"].isin(["élevé", "critique"])]
        top = (top if len(top) else orders).head(10)
        ui.show_df(top[["order_id", "supplier_name", "priority", "risk_score", "overdue_days", "drivers"]], key=key,
                   level_col="Priorité")
    elif table_id == "suppliers":
        sc = ctx.suppliers()
        if sc.empty:
            st.info("Aucun fournisseur avec les filtres actuels.")
            return
        ui.show_df(sc.head(10)[["rank", "supplier_name", "risk_score", "level", "confidence", "n_obs", "late_rate"]],
                   key=key, level_col="Niveau")
    else:
        an = ctx.anomalies()
        top = an[an["severity"] == "élevé"].head(10) if not an.empty else an
        if top.empty:
            st.success("Aucun signal d'anomalie majeur.")
            return
        ui.show_df(top[["type_label", "entity", "detail"]], key=key)


def _body(w: Widget, ctx: Ctx, cp: Copilot, key: str) -> None:
    try:
        if w.kind == "kpis":
            cards = [compute_kpi(ctx.fdf, k, ctx.settings, source_df=ctx.df) for k in w.kpis if k in CATALOG]
            ui.metric_cards(cards, key=key)
        elif w.kind == "chart":
            ui.show_fig(_chart_fig(w.chart_id or "", ctx), key, card=False)
        elif w.kind == "table":
            _table(w.table_id or "", ctx, key)
        elif w.kind == "kpi_chart" and w.config is not None:
            render_dashboard(db.execute(ctx.fdf, w.config, ctx.settings), key, compact=True)
        elif w.kind == "ai" and w.plan is not None:
            render_answer(cp.run_plan(w.plan), key, ctx.store, compact=True)
    except Exception as exc:  # un bloc défaillant ne doit jamais casser tout le tableau de bord
        st.warning(f"Ce bloc ne peut pas être calculé avec les données actuelles ({type(exc).__name__}).")


def _settings(w: Widget) -> None:
    """Réglages d'un bloc (mode édition) : modifie directement le bloc."""
    k = w.id
    if w.kind != "chart":
        title = st.text_input("Titre du bloc", w.title, key=f"ti_{k}")
        if title.strip():
            w.title = title.strip()
    if w.kind == "kpis":
        sel = st.multiselect("Indicateurs affichés", list(CATALOG), default=w.kpis, key=f"ms_{k}",
                             format_func=lambda x: CATALOG[x].name)
        if sel:
            w.kpis = sel
    elif w.kind == "chart":
        cid = st.selectbox("Graphique", list(CHARTS), index=list(CHARTS).index(w.chart_id or "deliveries_month"),
                           format_func=CHARTS.get, key=f"ch_{k}")
        w.chart_id, w.title = cid, CHARTS[cid]
    elif w.kind == "table":
        tid = st.selectbox("Tableau", list(TABLES), index=list(TABLES).index(w.table_id or "orders_priority"),
                           format_func=TABLES.get, key=f"tb_{k}")
        w.table_id = tid
    elif w.kind == "kpi_chart" and w.config is not None:
        c = w.config
        c1, c2 = st.columns(2)
        sel = c1.multiselect("KPI", list(CATALOG), default=[x for x in c.kpis if x in CATALOG], key=f"kk_{k}",
                             format_func=lambda x: CATALOG[x].name)
        dims = [None, *DIMENSIONS]
        dim = c2.selectbox("Regrouper par", dims, index=dims.index(c.dimension), key=f"kd_{k}",
                           format_func=lambda d: "— indicateur global —" if d is None else DIMENSIONS[d])
        c3, c4, c5 = st.columns(3)
        types = list(CHART_TYPES)
        ct = c3.selectbox("Type de graphique", types, index=types.index(c.chart_type) if c.chart_type in types else 0,
                          format_func=CHART_TYPES.get, key=f"kc_{k}")
        top = c4.number_input("Afficher les N premiers (0 = tous)", 0, 100, c.top_n or 0, key=f"kt_{k}")
        pl = list(PERIODS)
        cur = next((n for n, p in PERIODS.items() if p == c.period), pl[0])
        per = c5.selectbox("Période", pl, index=pl.index(cur), key=f"kp_{k}")
        if sel:
            w.config = c.model_copy(update={"kpis": sel, "dimension": dim, "chart_type": ct, "top_n": int(top) or None,
                                            "period": PERIODS[per], "title": w.title})


def _widget(w: Widget, i: int, n: int, layout: Layout, ctx: Ctx, cp: Copilot, editing: bool) -> None:
    with st.container(border=(editing or w.kind != "kpis")):
        if editing:
            h = st.columns([6, 1, 1, 1, 1])
            h[0].markdown(f"**{w.title}**  \n<span class='chip'>{KIND_LABEL[w.kind]}</span>", unsafe_allow_html=True)
            h[1].button("⬆️", key=f"up_{w.id}", help="Monter", on_click=layout.move, args=(w.id, -1), disabled=i == 0)
            h[2].button("⬇️", key=f"dn_{w.id}", help="Descendre", on_click=layout.move, args=(w.id, 1), disabled=i == n - 1)
            h[3].button("↔️", key=f"sz_{w.id}", help=f"Largeur : {'pleine' if w.size == 'full' else 'moitié'} (cliquer pour changer)",
                        on_click=layout.toggle_size, args=(w.id,))
            h[4].button("🗑️", key=f"rm_{w.id}", help="Supprimer ce bloc", on_click=layout.remove, args=(w.id,))
            with st.expander("⚙️ Réglages de ce bloc"):
                _settings(w)
        elif w.kind in ("kpis", "table", "kpi_chart", "ai"):
            st.markdown(f"**{w.title}**")
        _body(w, ctx, cp, f"w_{w.id}")


# --------------------------------------------------------------------------- ajout de blocs
def _toast(msg: str) -> None:
    st.toast(msg, icon="✅")


def _add_kpis_cb(layout: Layout) -> None:
    sel = st.session_state.get("add_kpis_sel") or []
    if not sel:
        return
    layout.add(Widget(kind="kpis", title=st.session_state.get("add_kpis_title") or "Indicateurs", size="full", kpis=sel))
    st.session_state.add_kpis_sel = []
    _toast("Bloc d'indicateurs ajouté.")


def _add_chart_cb(layout: Layout) -> None:
    layout.add(Widget(kind="chart", chart_id=st.session_state.get("add_chart_sel") or "deliveries_month"))
    _toast("Graphique ajouté.")


def _add_table_cb(layout: Layout) -> None:
    layout.add(Widget(kind="table", table_id=st.session_state.get("add_table_sel") or "orders_priority", size="full"))
    _toast("Tableau ajouté.")


def _add_panel(layout: Layout) -> None:
    with st.expander("➕ Ajouter un bloc à ce tableau de bord", expanded=False):
        t1, t2, t3, t4 = st.tabs(["Indicateurs (cartes)", "Graphique prêt à l'emploi", "KPI par fournisseur, catégorie…", "Tableau"])
        with t1:
            st.caption("Choisissez les KPI à afficher sous forme de cartes.")
            st.multiselect("KPI", list(CATALOG), key="add_kpis_sel",
                           format_func=lambda x: f"{CATALOG[x].name}  ·  {CATALOG[x].family}")
            st.text_input("Titre du bloc", "Mes indicateurs", key="add_kpis_title")
            st.button("Ajouter les indicateurs", key="add_kpis_btn", type="primary", on_click=_add_kpis_cb, args=(layout,))
        with t2:
            st.selectbox("Graphique", list(CHARTS), format_func=CHARTS.get, key="add_chart_sel")
            st.button("Ajouter le graphique", key="add_chart_btn", type="primary", on_click=_add_chart_cb, args=(layout,))
        with t3:
            st.caption("Comparez un ou plusieurs KPI selon une dimension (fournisseur, catégorie, mois…).")
            with st.form("add_kc_form"):
                c1, c2 = st.columns(2)
                kp = c1.multiselect("KPI", list(CATALOG), default=["late_rate"], format_func=lambda x: CATALOG[x].name)
                dim = c2.selectbox("Regrouper par", list(DIMENSIONS), format_func=DIMENSIONS.get)
                c3, c4, c5 = st.columns(3)
                ct = c3.selectbox("Graphique", list(CHART_TYPES), format_func=CHART_TYPES.get)
                per = c4.selectbox("Période", list(PERIODS))
                top = c5.number_input("Afficher les N premiers (0 = tous)", 0, 100, 10)
                title = st.text_input("Titre du bloc", "")
                if st.form_submit_button("Ajouter ce bloc", type="primary"):
                    if not kp:
                        st.error("Choisissez au moins un KPI.")
                    else:
                        name = title.strip() or f"{' / '.join(CATALOG[k].name for k in kp[:2])} par {DIMENSIONS[dim].lower()}"
                        layout.add(Widget(kind="kpi_chart", size="full", config=DashboardConfig(
                            title=name, kpis=kp, dimension=dim, chart_type=ct, top_n=int(top) or None,  # type: ignore[arg-type]
                            period=PERIODS[per])))
                        _toast("Bloc ajouté.")
                        st.rerun()
        with t4:
            st.selectbox("Tableau", list(TABLES), format_func=TABLES.get, key="add_table_sel")
            st.button("Ajouter le tableau", key="add_table_btn", type="primary", on_click=_add_table_cb, args=(layout,))


# --------------------------------------------------------------------------- KPI suggérés par l'IA
@st.cache_data(show_spinner=False, max_entries=16)
def _suggestions(fkey: str, sjson: str, used: tuple[str, ...], _df) -> list[KPISuggestion]:
    from src.config import Settings

    return recommend_kpis(_df, Settings.model_validate_json(sjson), exclude=set(used), limit=5)


def _add_suggestion_cb(layout: Layout, sug: KPISuggestion, ctx: Ctx) -> None:
    if sug.proposal is not None:  # nouveau KPI : validation humaine = ce clic
        activate(sug.proposal)
        ctx.store.save_custom_kpi(sug.proposal.id, sug.proposal.model_dump_json(), "validé")
        layout.add_kpis([sug.proposal.id], "KPI proposés par l'IA")
    elif sug.kpi_id:
        layout.add_kpis([sug.kpi_id], "KPI proposés par l'IA")
    _toast(f"« {sug.name} » ajouté au tableau de bord.")


def _suggestions_panel(layout: Layout, ctx: Ctx) -> None:
    used = tuple(sorted(layout.used_kpis()))
    sugs = _suggestions(ctx.fkey, ctx.sjson, used, ctx.fdf)
    with st.expander(f"💡 {len(sugs)} KPI recommandés par l'IA pour vos données", expanded=False):
        if not sugs:
            st.success("Votre tableau de bord couvre déjà les indicateurs les plus utiles pour ces données.")
            return
        st.caption("Recommandations fondées sur l'état réel de vos commandes (valeurs calculées par le moteur). "
                   "Un nouvel indicateur n'est ajouté au catalogue qu'après votre validation (clic sur « Ajouter »).")
        for i, s_ in enumerate(sugs):
            c1, c2, c3 = st.columns([3, 6, 2])
            tag = " <span class='chip warn'>nouveau KPI</span>" if s_.proposal else ""
            c1.markdown(f"**{s_.name}**{tag}  \nValeur actuelle : **{s_.value}**", unsafe_allow_html=True)
            c2.markdown(s_.reason)
            if s_.proposal:
                c2.caption(f"Formule : {s_.proposal.formula} · Limites : {s_.proposal.limits}")
            c3.button("➕ Ajouter", key=f"sug_{i}_{s_.name}", on_click=_add_suggestion_cb, args=(layout, s_, ctx),
                      width="stretch")


# --------------------------------------------------------------------------- réponse de l'IA épinglable
def pinnable(q: str, ans: CopilotAnswer) -> Widget | None:
    if ans.status in ("unsupported", "ambiguous") or ans.plan is None:
        return None
    title = q[:60]
    if ans.intent == "kpi_advice" and ans.kpis:
        return Widget(kind="kpis", title=title, size="full", kpis=[k.kpi_id for k in ans.kpis])
    if ans.intent in ("dashboard", "kpi_query") and ans.dashboard is not None:
        return Widget(kind="kpi_chart", size="full", config=ans.dashboard.config.model_copy(update={"title": title}))
    return Widget(kind="ai", title=title, size="full", plan=ans.plan)


def _pin_cb(layout: Layout, w: Widget) -> None:
    layout.add(w, top=True)
    st.session_state.pop("dash_answer", None)
    _toast("Épinglé en haut de votre tableau de bord.")


def _answer_panel(layout: Layout, ctx: Ctx) -> None:
    q, ans = st.session_state["dash_answer"]
    w = pinnable(q, ans)
    with st.container(border=True):
        h = st.columns([6, 2, 1])
        h[0].markdown(f"**🤖 Réponse de l'IA à :** « {q} »")
        if w is not None:
            h[1].button("📌 Épingler", key="pin_btn", type="primary", on_click=_pin_cb, args=(layout, w),
                        help="Ajoute cette analyse en haut de votre tableau de bord (elle se recalcule avec les données).",
                        width="stretch")
        h[2].button("✖", key="close_ans", help="Fermer la réponse", on_click=lambda: st.session_state.pop("dash_answer", None))
        render_answer(ans, "dash_ans", ctx.store)


# --------------------------------------------------------------------------- page
def _save_cb(layout: Layout, ctx: Ctx) -> None:
    name = (st.session_state.get("save_name") or "").strip()
    if not name:
        st.toast("Donnez un nom au tableau de bord.", icon="⚠️")
        return
    layout.name = name
    ctx.store.save_dashboard(name, layout.model_dump_json())
    st.session_state.dash_choice_next = f"saved:{name}"
    st.session_state.dash_loaded = f"saved:{name}"
    _toast(f"Tableau de bord « {name} » enregistré.")


def _delete_cb(name: str, ctx: Ctx) -> None:
    ctx.store.delete_dashboard(name)
    st.session_state.dash_choice_next = f"preset:{next(iter(PRESETS))}"
    _toast("Tableau de bord supprimé.")


def render(ctx: Ctx) -> None:
    ui.page_header("📊 Tableaux de bord", "Choisissez un tableau de bord, adaptez-le à votre façon, "
                   "ou demandez une analyse à l'IA et épinglez le résultat.")
    cp = get_copilot(ctx)

    # 1) question à l'IA
    q = ask_bar("dash", ASK_EXAMPLES)
    if q:
        with st.spinner("L'IA analyse vos données…"):
            ans = cp.ask(q)
        st.session_state.dash_answer = (q, ans)

    # 2) tableau de bord actif
    saved = _saved(ctx)
    options = [f"preset:{n}" for n in PRESETS] + [f"saved:{n}" for n in saved] + ["blank"]
    if "dash_choice_next" in st.session_state:
        st.session_state.dash_choice = st.session_state.pop("dash_choice_next")
    if st.session_state.get("dash_choice") not in options:
        st.session_state.dash_choice = options[0]
    bar = st.columns([4, 2, 2, 2])
    choice = bar[0].selectbox("Tableau de bord", options, key="dash_choice", format_func=_choice_label,
                              help="Modèles prêts à l'emploi (📋), vos tableaux enregistrés (⭐) ou une page blanche.")
    if st.session_state.get("dash_loaded") != choice or "dash_layout" not in st.session_state:
        st.session_state.dash_layout = _load_choice(choice, saved)
        st.session_state.dash_loaded = choice
    layout: Layout = st.session_state.dash_layout

    editing = bar[1].toggle("✏️ Personnaliser", key="dash_edit",
                            help="Ajouter, déplacer, modifier ou supprimer des blocs.")
    with bar[2].popover("💾 Enregistrer", width="stretch"):
        st.text_input("Nom du tableau de bord", value=layout.name if choice == "blank" or choice.startswith("saved:") else
                      f"{layout.name} (perso)", key="save_name")
        st.button("Enregistrer", key="save_btn", type="primary", on_click=_save_cb, args=(layout, ctx))
        if choice.startswith("saved:"):
            st.button("🗑️ Supprimer ce tableau", key="del_btn", on_click=_delete_cb, args=(choice.partition(":")[2], ctx))
    if bar[3].button("↺ Remettre à l'origine", width="stretch", help="Annule vos modifications non enregistrées."):
        st.session_state.dash_loaded = None
        st.rerun()

    if choice.startswith("preset:"):
        st.caption(PRESETS[choice.partition(":")[2]][0] + " Cliquez sur « Personnaliser » pour l'adapter, puis « Enregistrer ».")
    elif choice == "blank":
        st.caption("Page blanche : activez « Personnaliser » puis ajoutez vos blocs, ou posez une question à l'IA et épinglez la réponse.")

    if "dash_answer" in st.session_state:
        _answer_panel(layout, ctx)

    _suggestions_panel(layout, ctx)

    if editing:
        st.info("**Mode personnalisation** : chaque bloc a ses boutons (⬆️ ⬇️ déplacer, ↔️ largeur, 🗑️ supprimer) et ses réglages. "
                "N'oubliez pas d'enregistrer.")
        _add_panel(layout)

    if not layout.widgets:
        ui.empty_state("Ce tableau de bord est vide.", "Activez « ✏️ Personnaliser » pour ajouter des blocs, ou posez une question à l'IA.")
        return
    n = len(layout.widgets)
    for row in layout.rows():
        cols = st.columns(len(row)) if len(row) > 1 else [st.container()]
        for col, w in zip(cols, row, strict=False):
            with col:
                _widget(w, layout.index_of(w.id), n, layout, ctx, cp, editing)
