"""AI Copilot : « l'IA comprend, le moteur calcule, l'IA explique » (CDC §5.1).

Flux : question → plan structuré validé (règles locales, LLM optionnel) → exécution par le moteur déterministe →
synthèse construite à partir des chiffres CALCULÉS → recommandations → limites.
Les chiffres ne proviennent jamais d'un LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.ai import dashboard_builder as db
from src.ai.intent_parser import parse_question, sanitize
from src.ai.kpi_proposals import KPIProposal, propose_kpi
from src.ai.kpi_selector import advise
from src.ai.llm import LLMClient
from src.ai.plan import AnalysisPlan, DashboardConfig, PeriodSpec
from src.ai.recommendations import Recommendation, generate_recommendations
from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.kpi_engine import CATALOG, DIMENSIONS, KPIResult, compute_by, compute_kpi
from src.analytics.order_scoring import score_orders
from src.analytics.root_cause import DISCLAIMER as RC_DISCLAIMER
from src.analytics.root_cause import delay_reasons, root_cause_table
from src.analytics.simulation import SimulationResult, simulate_supplier_delay
from src.analytics.supplier_scoring import score_suppliers
from src.config import RULES_VERSION, Settings
from src.data.processor import as_of_of
from src.reporting.report_generator import ReportContent, build_report
from src.storage import Store

EXAMPLES = [
    "Analyse les retards par fournisseur",
    "Quelles commandes nécessitent une relance ?",
    "Quels fournisseurs voient leurs performances se dégrader ?",
    "Génère une synthèse des risques de cette période",
]


@dataclass
class CopilotAnswer:
    status: str  # ok | ambiguous | unsupported | insufficient
    intent: str
    summary: str
    plan: AnalysisPlan | None = None
    kpis: list[KPIResult] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    figures: list[tuple[str, Any]] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    dashboard: db.DashboardResult | None = None
    proposal: KPIProposal | None = None
    simulation: SimulationResult | None = None
    report: ReportContent | None = None
    suggestions: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    explanation: list[dict] = field(default_factory=list)


def _v(r: KPIResult) -> str:
    return r.display() if r.value is not None else "non fiable"


class Copilot:
    def __init__(self, df: pd.DataFrame, settings: Settings | None = None, store: Store | None = None,
                 llm: LLMClient | None = None, dataset_id: str = "synthetic") -> None:
        self.df = df
        self.settings = settings or Settings()
        self.store = store
        self.llm = llm
        self.dataset_id = dataset_id
        self.dashboard_config: DashboardConfig | None = None
        self.known = db.known_values(df)
        self.last_llm_error: str | None = None

    # ------------------------------------------------------------------ point d'entrée
    def ask(self, question: str) -> CopilotAnswer:
        q = sanitize(question)
        answer: CopilotAnswer | None = None
        if self.dashboard_config is not None and db.is_followup(q):
            cfg, changes = db.apply_instruction(self.dashboard_config, q, self.known)
            if changes:
                self.dashboard_config = cfg
                answer = self._dashboard_answer(cfg, AnalysisPlan(intent="dashboard", question=q, kpis=cfg.kpis,
                                                                  dimension=cfg.dimension), changes=changes)
        if answer is None:
            plan = self._plan(q)
            answer = self._dispatch(plan)
        self._log(q, answer)
        return answer

    def run_plan(self, plan: AnalysisPlan) -> CopilotAnswer:
        """Rejoue une analyse à partir de son plan (ENF-15)."""
        return self._dispatch(plan)

    def _plan(self, q: str) -> AnalysisPlan:
        rules = parse_question(q, self.known)
        if rules.intent == "unsupported" and "garde:dur" in rules.notes:  # garde-fou dur, avant tout appel LLM
            return rules
        if self.llm is not None and self.llm.available:
            p = self.llm.parse_plan(q)
            self.last_llm_error = self.llm.last_error
            if p is not None and p.intent != "unsupported":
                return p
        return rules

    def _log(self, q: str, a: CopilotAnswer) -> None:
        if self.store is None:
            return
        try:
            self.store.log_analysis(q, a.intent, a.plan.model_dump_json() if a.plan else "{}", a.summary,
                                    self.dataset_id, RULES_VERSION)
        except Exception:
            pass

    # ------------------------------------------------------------------ dispatch
    def _dispatch(self, plan: AnalysisPlan) -> CopilotAnswer:
        handlers = {
            "kpi_query": self._kpi_query, "dashboard": self._dashboard, "ranking": self._ranking,
            "order_list": self._order_list, "degradation": self._degradation, "summary": self._summary,
            "root_cause": self._root_cause, "anomalies": self._anomalies, "recommendations": self._recommendations,
            "kpi_suggestion": self._kpi_suggestion, "kpi_advice": self._kpi_advice, "simulation": self._simulation,
        }
        if plan.intent == "unsupported":
            return CopilotAnswer("unsupported", plan.intent, plan.unsupported_reason or "Demande non prise en charge.",
                                 plan, suggestions=EXAMPLES, limits=["Aucun calcul n'a été exécuté."])
        if plan.intent == "ambiguous":
            return CopilotAnswer("ambiguous", plan.intent, plan.clarification or "Pouvez-vous préciser votre question ?",
                                 plan, suggestions=EXAMPLES, limits=["Aucun calcul n'a été exécuté tant que la demande est ambiguë."])
        try:
            ans = handlers[plan.intent](plan)
        except KeyError as exc:
            return CopilotAnswer("insufficient", plan.intent, f"Donnée ou champ indisponible : {exc}.", plan,
                                 limits=["Calcul impossible avec les colonnes importées."])
        ans.trace = {"source_du_plan": plan.source, "plan": plan.model_dump(mode="json"),
                     "date_de_référence": str(as_of_of(self.df).date()), "jeu_de_données": self.dataset_id,
                     "version_des_règles": RULES_VERSION, **ans.trace}
        return ans

    # ------------------------------------------------------------------ dashboards / KPI
    def _dashboard_answer(self, cfg: DashboardConfig, plan: AnalysisPlan, changes: list[str] | None = None) -> CopilotAnswer:
        res = db.execute(self.df, cfg, self.settings)
        lines = []
        if changes:
            lines.append("Dashboard modifié : " + " ; ".join(changes) + ".")
        else:
            lines.append(f"Dashboard « {cfg.title} » construit sur {res.n_lines} lignes ({res.n_orders} commandes), "
                         f"période : {res.period_label}.")
        scope = cfg.describe(res.as_of)
        if scope:
            lines.append("Périmètre — " + " ; ".join(scope) + ".")
        for c in res.cards[:4]:
            if c.available:
                lines.append(f"• {c.name} : {_v(c)} (n={c.n_obs}, {c.n_excluded} exclues)")
        if res.prev_cards:
            for c, p in zip(res.cards, res.prev_cards, strict=False):
                if c.value is not None and p.value is not None and c.unit in ("%", "j", "/100"):
                    lines.append(f"  vs période précédente : {p.display()} ({c.value - p.value:+.1f})")
        if not res.table.empty and cfg.dimension:
            col, unit = None, ""
            for k in res.trace["kpis"]:
                cols = [c for c in res.table.columns if c == CATALOG[k].name or str(c).startswith(CATALOG[k].name + " ·")]
                if cols:
                    col, unit = cols[-1], CATALOG[k].unit
                    break
            top = res.table.dropna(subset=[col]).head(3) if col else res.table.head(0)
            if len(top):
                lines.append(f"Premiers résultats ({DIMENSIONS[cfg.dimension]}, {col}) : " + " ; ".join(
                    f"{r[cfg.dimension]} {r[col]:.1f}{' %' if unit == '%' else ''}" for _, r in top.iterrows()) + ".")
            lines.append(f"{len(res.table)} groupe(s) affiché(s).")
        elif cfg.dimension:
            lines.append("Aucun groupe ne satisfait les critères (périmètre, volume minimum ou seuils).")
        status = "ok" if any(c.value is not None for c in res.cards) or not res.table.empty else "insufficient"
        limits = [w for w in res.warnings] + [c.note for c in res.cards if c.note and c.sufficient is False and c.available]
        limits.append("Calculs déterministes ; période appliquée à la date promise ; annulées exclues, non échues non comptées en retard.")
        return CopilotAnswer(status, "dashboard", "\n".join(lines), plan, kpis=res.cards,
                             tables=[("Résultats", res.table)] if not res.table.empty else [], figures=res.figures,
                             limits=list(dict.fromkeys(limits)), trace=res.trace, dashboard=res,
                             explanation=res.explanation, changes=changes or [])

    def _dashboard(self, plan: AnalysisPlan) -> CopilotAnswer:
        title = (plan.question[:60] + "…") if len(plan.question) > 60 else (plan.question or "Dashboard")
        cfg = plan.to_dashboard(title)
        self.dashboard_config = cfg
        return self._dashboard_answer(cfg, plan)

    def _kpi_query(self, plan: AnalysisPlan) -> CopilotAnswer:
        cfg = plan.to_dashboard(plan.question[:60] or "KPI")
        cfg.dimension = None
        self.dashboard_config = cfg
        ans = self._dashboard_answer(cfg, plan)
        ans.intent = "kpi_query"
        if all(c.value is None for c in ans.kpis):
            ans.status = "insufficient"
        return ans

    def _ranking(self, plan: AnalysisPlan) -> CopilotAnswer:
        cfg = plan.to_dashboard(plan.question[:60] or "Classement")
        cfg.dimension = cfg.dimension or "supplier_name"
        best_first = any("meilleurs d'abord" in n for n in plan.notes)
        top_n, cfg.top_n = cfg.top_n, None  # le tronquage est appliqué APRÈS exclusion des données insuffisantes
        res = db.execute(self.df, cfg, self.settings)
        table = res.table
        lim: list[str] = list(res.warnings)
        lines = []
        if not table.empty:
            first = CATALOG[cfg.kpis[0]]
            col = first.name
            ok = table.dropna(subset=[col])
            n_bad = len(table) - len(ok)
            if n_bad:
                lim.append(f"{n_bad} fournisseur(s) exclus du classement : données insuffisantes (n < {self.settings.min_obs}).")
            # tri : pire en premier (valeur haute si higher_is_better == False)
            asc = bool(first.higher_is_better)
            ok = ok.sort_values(col, ascending=(not asc) if best_first else asc)
            table = ok.head(top_n or 10).reset_index(drop=True)
            res.table = table
            lines.append(f"Classement des fournisseurs selon « {col} » ({'meilleurs' if best_first else 'plus défavorables'} d'abord), "
                         f"période : {res.period_label}.")
            for i, r in table.head(5).iterrows():
                extra = f", n={int(r['Observations'])}" if "Observations" in table.columns else ""
                val = f"{r[col]:.1f}{' %' if first.unit == '%' else ''}"
                lines.append(f"{i + 1}. {r[cfg.dimension]} — {val}{extra}")
        else:
            lines.append("Aucun fournisseur n'a de données suffisantes sur ce périmètre.")
        lim.append("Un fournisseur à faible historique n'est pas classé comme un fournisseur à historique conséquent.")
        return CopilotAnswer("ok" if not table.empty else "insufficient", "ranking", "\n".join(lines), plan,
                             kpis=res.cards, tables=[("Classement", table)] if not table.empty else [],
                             figures=res.figures, limits=lim, trace=res.trace, dashboard=res, explanation=res.explanation)

    # ------------------------------------------------------------------ commandes / fournisseurs
    def _scoped_df(self, plan: AnalysisPlan) -> pd.DataFrame:
        cfg = plan.to_dashboard()
        return db.apply_scope(self.df, cfg, None)

    def _order_list(self, plan: AnalysisPlan) -> CopilotAnswer:
        d = self._scoped_df(plan)
        sup = score_suppliers(self.df, self.settings)
        orders = score_orders(d, self.settings, supplier_scores=sup)
        if orders.empty:
            return CopilotAnswer("insufficient", "order_list", "Aucune commande ouverte sur ce périmètre.", plan)
        urgent = orders[orders["priority"].isin(["élevé", "critique"])]
        top = (urgent if len(urgent) else orders).head(plan.top_n or 15)
        lines = [f"{len(urgent)} commande(s) ouvertes sur {len(orders)} sont de priorité élevée ou critique et appellent "
                 "une relance ou une intervention :"]
        for _, r in top.head(5).iterrows():
            lines.append(f"• {r['order_id']} ({r['supplier_name']}) — {r['priority']}, score {r['risk_score']:.0f}/100 — {r['drivers']}")
        recs = [r for r in generate_recommendations(self.df, self.settings) if r.entity in set(top["order_id"])][:8]
        view = top[["rank", "order_id", "supplier_name", "priority", "risk_score", "criticality_label", "overdue_days",
                    "days_to_due", "remaining_qty", "value_remaining", "missing_confirmation", "drivers",
                    "missing_info"]]
        return CopilotAnswer(
            "ok", "order_list", "\n".join(lines), plan, tables=[("Commandes à relancer / prioriser", view)],
            recommendations=recs,
            limits=["Priorité = score pondéré (hypothèses POC) + règles d'urgence/criticité ; elle ne remplace pas le jugement métier.",
                    "Retard constaté à la date de référence ; la cause n'est pas connue."]
            + ([f"Informations manquantes sur certaines commandes : {top['missing_info'].replace('', pd.NA).dropna().iloc[0]}."]
               if top["missing_info"].replace("", pd.NA).notna().any() else []))

    def _degradation(self, plan: AnalysisPlan) -> CopilotAnswer:
        d = self._scoped_df(plan)
        as_of = as_of_of(self.df)
        w = pd.Timedelta(days=90)
        rec = d[(d["promised_date"] > as_of - w) & (d["promised_date"] <= as_of)]
        prv = d[(d["promised_date"] > as_of - 2 * w) & (d["promised_date"] <= as_of - w)]
        a = compute_by(rec, "otd", "supplier_name", self.settings)
        b = compute_by(prv, "otd", "supplier_name", self.settings)
        m = a.merge(b, on="supplier_name", suffixes=("_récent", "_précédent"))
        m = m[m["sufficient_récent"] & m["sufficient_précédent"]].copy()
        m["Δ OTD (pts)"] = m["value_récent"] - m["value_précédent"]
        m = m.sort_values("Δ OTD (pts)")
        view = m[["supplier_name", "value_récent", "n_obs_récent", "value_précédent", "n_obs_précédent", "Δ OTD (pts)"]].rename(
            columns={"supplier_name": "Fournisseur", "value_récent": "OTD 90 j (%)", "n_obs_récent": "n récent",
                     "value_précédent": "OTD 90 j précédents (%)", "n_obs_précédent": "n précédent"})
        worse = view[view["Δ OTD (pts)"] <= -15]
        excl = len(set(a["supplier_name"]) | set(b["supplier_name"])) - len(m)
        lines = [f"{len(worse)} fournisseur(s) voient leur OTD baisser d'au moins 15 points entre les 90 derniers jours et "
                 "les 90 jours précédents :" if len(worse) else
                 "Aucun fournisseur ne montre de baisse d'OTD ≥ 15 points entre les deux fenêtres de 90 jours."]
        for _, r in worse.head(5).iterrows():
            lines.append(f"• {r['Fournisseur']} : {r['OTD 90 j (%)']:.0f} % (n={int(r['n récent'])}) contre "
                         f"{r['OTD 90 j précédents (%)']:.0f} % (n={int(r['n précédent'])}) → {r['Δ OTD (pts)']:+.0f} pts")
        figs = []
        if not view.empty:
            from src.visualization import dashboard as viz
            t = view.rename(columns={"Fournisseur": "supplier_name", "Δ OTD (pts)": "value"})[["supplier_name", "value"]]
            t["n_obs"] = view["n récent"].values
            figs.append(("Variation de l'OTD (pts)", viz.fig_kpi(t.head(15), "supplier_name", "fournisseur", "Variation d'OTD", "pts")))
        return CopilotAnswer(
            "ok" if not view.empty else "insufficient", "degradation", "\n".join(lines), plan,
            tables=[("Évolution de l'OTD par fournisseur", view)], figures=figs,
            limits=[f"{excl} fournisseur(s) non évalués : moins de {self.settings.min_obs} observations sur une des fenêtres."
                    if excl else "Fenêtres de 90 jours ; n affiché pour chaque fournisseur.",
                    "Une baisse sur de petits effectifs peut être du bruit ; la cause n'est pas établie."])

    def _summary(self, plan: AnalysisPlan) -> CopilotAnswer:
        period = plan.period if plan.period.kind != "all" else PeriodSpec(kind="last_days", n=90)
        rc = build_report(self.df, self.settings, period)
        lines = ["Observations factuelles :"] + [f"• {t}" for t in rc.facts[:7]]
        lines += ["", "Interprétations (à valider) :"] + [f"• {t}" for t in rc.interpretations[:5]]
        lines += ["", "Propositions (validation humaine requise) :"] + [f"• {t}" for t in rc.proposals[:4]]
        return CopilotAnswer("ok", "summary", "\n".join(lines), plan, kpis=rc.kpis,
                             tables=[("Fournisseurs", rc.tables["Fournisseurs"].head(10))] if not rc.tables["Fournisseurs"].empty else [],
                             recommendations=rc.recommendations[:6], limits=rc.limits, report=rc)

    def _root_cause(self, plan: AnalysisPlan) -> CopilotAnswer:
        d = self._scoped_df(plan)
        rc = root_cause_table(d, self.settings)
        flagged = rc[rc["signal"] != "—"] if not rc.empty else rc
        reasons = delay_reasons(d)
        blocked = d[d["is_open"] & d["blocked"]]
        unconf = d[d["missing_confirmation"]]
        lines = ["Points de blocage et facteurs associés aux retards (associations observées, pas des causes confirmées) :"]
        lines.append(f"• {blocked['order_key'].nunique()} commande(s) ouvertes marquées bloquées ; "
                     f"{unconf['order_key'].nunique()} sans confirmation fournisseur.")
        over = flagged[flagged["signal"] == "sur-représenté"].head(4) if not flagged.empty else flagged
        for _, r in over.iterrows():
            lines.append(f"• {r['dimension']} = {r['niveau']} : {r['taux_retard']:.0f} % de retards (n={r['n']}) vs "
                         f"{r['reste_%']:.0f} % ailleurs ({r['écart_pts']:+.0f} pts, p={r['p_value']:.3f})")
        if not reasons.empty:
            t0 = reasons.iloc[0]
            lines.append(f"• Motif déclaré le plus fréquent : « {t0['motif_déclaré']} » ({t0['part_%']:.0f} % des retards).")
        tables = []
        if not flagged.empty:
            tables.append(("Facteurs associés (écarts significatifs)", flagged))
        if not reasons.empty:
            tables.append(("Motifs de retard déclarés", reasons))
        return CopilotAnswer("ok" if tables or len(blocked) else "insufficient", "root_cause", "\n".join(lines), plan,
                             tables=tables, limits=[RC_DISCLAIMER,
                                                     f"Seuil de signal : n ≥ {self.settings.min_obs}, p < 0,05 et écart ≥ 10 points."])

    def _anomalies(self, plan: AnalysisPlan) -> CopilotAnswer:
        an = detect_anomalies(self.df, self.settings)
        if an.empty:
            return CopilotAnswer("ok", "anomalies", "Aucune anomalie détectée par les règles actuelles.", plan)
        counts = an.groupby("type_label").size().sort_values(ascending=False)
        lines = [f"{len(an)} signal(aux) à revoir ({int((an['severity'] == 'élevé').sum())} de sévérité élevée) :"]
        lines += [f"• {k} : {v}" for k, v in counts.head(6).items()]
        top = an.head(25)[["severity", "type_label", "entity", "date", "detail", "evidence", "method"]]
        return CopilotAnswer("ok", "anomalies", "\n".join(lines), plan, tables=[("Anomalies", top)],
                             limits=["Un signal d'anomalie est un point de revue, pas une erreur avérée (faux positifs possibles).",
                                     "Méthodes : règles métier, IQR, z-score, fenêtres temporelles, Isolation Forest si n ≥ 300."])

    def _recommendations(self, plan: AnalysisPlan) -> CopilotAnswer:
        recs = generate_recommendations(self.df, self.settings)
        if not recs:
            return CopilotAnswer("ok", "recommendations", "Aucune action prioritaire identifiée par les règles actuelles.", plan)
        lines = [f"{len(recs)} recommandation(s) générée(s) — toutes soumises à validation humaine :"]
        lines += [f"• [{r.priority}] {r.action} — {r.problem}" for r in recs[:5]]
        return CopilotAnswer("ok", "recommendations", "\n".join(lines), plan, recommendations=recs,
                             tables=[("Recommandations", pd.DataFrame([r.row() for r in recs]))],
                             limits=["Recommandations fondées sur des règles ; elles ne sont jamais exécutées automatiquement."])

    # ------------------------------------------------------------------ KPI : conseil et nouveaux KPI
    def _kpi_advice(self, plan: AnalysisPlan) -> CopilotAnswer:
        adv = advise(self.df, plan.topic or plan.question)
        kpis = [compute_kpi(self.df, k, self.settings) for k in adv.available]
        lines = [f"Pour piloter « {adv.topic} », ces KPI du catalogue sont calculables avec vos données :"]
        for c in kpis:
            lines.append(f"• {c.name} : {_v(c)} — {CATALOG[c.kpi_id].definition}")
        if adv.unavailable:
            lines.append("Non calculables faute de champ :")
            lines += [f"• {CATALOG[k].name} (manque : {', '.join(m)})" for k, m in adv.unavailable]
            lines.append("→ Ajouter ces colonnes à l'export permettrait de les activer.")
        return CopilotAnswer("ok", "kpi_advice", "\n".join(lines), plan, kpis=kpis,
                             limits=["Sélection limitée au catalogue de KPI documentés ; formules à valider avec les utilisateurs métier."])

    def _kpi_suggestion(self, plan: AnalysisPlan) -> CopilotAnswer:
        p = propose_kpi(plan.question, self.df, self.settings)
        if p is None:
            return CopilotAnswer(
                "ambiguous", "kpi_suggestion",
                "Je ne peux proposer un nouvel indicateur que sur des gabarits sûrs : dérive des délais, variabilité du "
                "retard, part des retards sévères. Reformulez votre besoin (ex. « fournisseurs dont les délais deviennent "
                "progressivement moins fiables »).", plan, suggestions=EXAMPLES)
        lines = [f"Proposition d'indicateur : « {p.name} »", f"Formule : {p.formula}", f"Pertinence : {p.relevance}",
                 f"Limites : {p.limits}", f"Test sur vos données : {p.test_note}"]
        if p.test_overall is not None:
            lines.append(f"Valeur globale : {p.test_overall:.2f} {p.unit}")
        lines.append("Statut : proposé — il ne sera ajouté au catalogue qu'après validation humaine.")
        tab = pd.DataFrame(p.test_by_supplier)
        return CopilotAnswer("ok", "kpi_suggestion", "\n".join(lines), plan, proposal=p,
                             tables=[("Test par fournisseur (n ≥ seuil)", tab)] if not tab.empty else [],
                             limits=[p.limits, "Aucune activation automatique."])

    # ------------------------------------------------------------------ simulation
    def _simulation(self, plan: AnalysisPlan) -> CopilotAnswer:
        sup = score_suppliers(self.df, self.settings)
        open_by = self.df[self.df["is_open"]].groupby("supplier_name").size()
        notes = []
        supplier = plan.supplier
        if not supplier:
            cand = sup[sup["supplier_name"].isin(open_by.index)]
            if cand.empty:
                return CopilotAnswer("insufficient", "simulation", "Aucune commande ouverte à simuler.", plan)
            supplier = str(cand.iloc[0]["supplier_name"])
            notes.append(f"Fournisseur non précisé : simulation sur le fournisseur au score de risque le plus élevé ({supplier}). "
                         "Précisez un nom pour changer.")
        days = plan.simulation_days or 5
        sim = simulate_supplier_delay(self.df, supplier, days, self.settings)
        if sim.n_lines == 0:
            return CopilotAnswer("insufficient", "simulation", f"{supplier} n'a aucune commande ouverte à décaler.", plan)
        lines = [f"Simulation : {supplier} livre {days} jours plus tard que prévu.",
                 f"• {sim.n_orders} commande(s) ouvertes ({sim.n_lines} lignes) concernées ; {sim.n_newly_late} ligne(s) "
                 "basculeraient en retard.",
                 f"• {sim.n_escalated} commande(s) changeraient de niveau de priorité."]
        if sim.exposure_value is not None:
            lines.append(f"• Valeur d'achat du solde concerné : {sim.exposure_value:,.0f} €".replace(",", " "))
        view = sim.changes.drop(columns=["niveau_avant", "niveau_après"], errors="ignore").head(10) if not sim.changes.empty else pd.DataFrame()
        return CopilotAnswer("ok", "simulation", "\n".join(lines), plan, simulation=sim,
                             tables=[("Impact sur les priorités", view)] if not view.empty else [],
                             limits=notes + sim.limits)
