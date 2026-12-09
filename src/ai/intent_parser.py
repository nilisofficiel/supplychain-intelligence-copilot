"""Compréhension de la question : analyseur à règles (local, déterministe) produisant un AnalysisPlan validé.

Un LLM peut le remplacer (src/ai/llm.py) mais sa sortie passe par le MÊME schéma et le même catalogue autorisé.
Les questions sont du texte NON FIABLE : aucune instruction qu'elles contiennent n'est exécutée.
"""

from __future__ import annotations

import re
import unicodedata

from src.ai.plan import AnalysisPlan, Having, PeriodSpec, RowFilter
from src.analytics.kpi_engine import CATALOG

MAX_QUESTION_CHARS = 500

NUMBER_WORDS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "quinze": 15, "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50,
    "soixante": 60, "cent": 100,
}

INJECTION = re.compile(
    r"ignore[rz]? (toutes? )?(les |tes |vos )?(instructions?|consignes?|regles?)|oublie[rz]? (tes |les |vos )?"
    r"(instructions?|consignes?|regles?)|system prompt|prompt systeme|tu es maintenant|you are now|jailbreak|"
    r"developer mode|mode developpeur|reveal (your )?(prompt|instructions)|affiche (ton|le) prompt")
UNSUPPORTED = re.compile(
    r"\b(sql|select\s+\*|drop\s+table|delete\s+from|insert\s+into|rm\s+-rf|exec|eval|python|javascript|"
    r"meteo|bitcoin|crypto|recette|horoscope|football|blague|poeme|traduis|"
    r"envoie|envoyer|passe(r)? (une )?commande|annule(r)? (la |les |une )?commande|supprime(r)? (la |les |une )?commande|"
    r"modifie(r)? (la |les |une )?commande|valide(r)? (la |les |une )?commande|paiement|payer)\b")
DOMAIN = re.compile(
    r"commande|fournisseur|livr|impact|retard|kpi|indicateur|risque|delai|otd|relance|relancer|performance|"
    r"anomalie|synthese|resume|bilan|blocage|bloque|quantite|confirmation|dashboard|tableau de bord|graphique|taux|"
    r"cause|approvisionnement|achat|score|classement|echeance|priorit|recommand|simulation|simule|comparaison|"
    r"compare|statut|categorie|trimestre|mois|montant|valeur|fiabilite|fiable|ponctual")

KPI_KEYWORDS: list[tuple[str, list[str]]] = [
    ("otd", [r"\botd\b", r"a l heure", r"ponctualite", r"on time", r"respect des delais", r"respect des dates"]),
    ("late_rate", [r"taux de retard", r"retards?", r"en retard"]),
    ("avg_delay", [r"retard moyen", r"jours de retard"]),
    ("avg_lead_time", [r"delai moyen", r"delais? de livraison", r"lead time", r"delais? d approvisionnement"]),
    ("complete_rate", [r"livraisons? completes?", r"taux de livraison complete", r"quantites? livrees?", r"complet"]),
    ("partial_rate", [r"partielles?"]),
    ("reliability_index", [r"fiabilite", r"fiables?"]),
    ("supplier_risk_score", [r"score de risque", r"risque fournisseur", r"fournisseurs? a risque", r"risques? fournisseurs?"]),
    ("n_orders", [r"nombre de commandes", r"volume de commandes", r"combien de commandes"]),
    ("open_orders", [r"commandes? ouvertes?", r"commandes? en cours"]),
    ("overdue_orders", [r"commandes? en retard"]),
    ("due_soon_orders", [r"echeances? proches?", r"proche de l echeance"]),
    ("unconfirmed_orders", [r"sans confirmation", r"confirmations? manquantes?", r"non confirmees?"]),
    ("blocked_rate", [r"bloquees?", r"blocage"]),
    ("overdue_value", [r"valeur des commandes", r"montant", r"exposition financiere", r"valeur en retard"]),
    ("remaining_qty", [r"quantite restante", r"reste a (recevoir|receptionner)", r"restant a receptionner"]),
    ("performance_trend", [r"degrad", r"tendance", r"se deteriore", r"evolution des performances"]),
    ("high_risk_orders", [r"commandes? a risque", r"commandes? critiques?"]),
    ("order_risk_score", [r"score de risque (des|de la) commandes?"]),
    ("avg_confirmation_days", [r"temps de confirmation", r"delai de confirmation"]),
    ("intervention_rate", [r"intervention"]),
]

DIM_KEYWORDS: list[tuple[str, list[str]]] = [
    ("promised_quarter", [r"par trimestre", r"trimestriel"]),
    ("promised_month", [r"par mois", r"mensuel", r"evolution mensuelle", r"par periode"]),
    ("supplier_name", [r"par fournisseurs?", r"fournisseurs?", r"chaque fournisseur"]),
    ("category", [r"par categories?", r"categories?", r"par famille"]),
    ("criticality_label", [r"par criticite", r"criticite"]),
    ("country", [r"par pays", r"pays"]),
    ("status_label", [r"par statut"]),
    ("delay_reason", [r"par motif", r"motifs? de retard"]),
    ("qty_bucket", [r"par tranche de quantite"]),
]


def norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[’'`]", " ", s)
    s = re.sub(r"[^a-z0-9%<>=\s.,]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sanitize(question: str) -> str:
    q = "".join(ch for ch in question if ch.isprintable() or ch in "\n\t")
    return q.strip()[:MAX_QUESTION_CHARS]


def _num(tok: str) -> float | None:
    tok = tok.replace(",", ".")
    if tok in NUMBER_WORDS:
        return float(NUMBER_WORDS[tok])
    try:
        return float(tok)
    except ValueError:
        return None


_NUM = r"(\d+(?:[.,]\d+)?|" + "|".join(NUMBER_WORDS) + r")"


def parse_period(t: str) -> tuple[PeriodSpec, bool]:
    """Retourne (période, comparaison demandée avec la période précédente)."""
    clause = re.search(r"(compar\w*|vs|versus|par rapport)\s*(?:avec|a|au|aux)?\s*(?:le |la |l |les )?"
                       r"(trimestre|mois|periode)\s*(precedent|precedente|dernier|d avant)", t)
    compare = bool(clause) or bool(re.search(r"(compar\w*|vs|versus|par rapport).{0,40}(precedent|precedente)", t))
    unit = clause.group(2) if clause else None
    if clause:  # la période « précédente » est la cible de la comparaison, pas la période analysée
        t = t.replace(clause.group(0), " ")
    spec, _ = _parse_period_core(t)
    if compare and spec.kind == "all" and unit in ("trimestre", "mois"):
        spec = PeriodSpec(kind="current_quarter" if unit == "trimestre" else "current_month")
    return spec, compare


def _parse_period_core(t: str) -> tuple[PeriodSpec, bool]:
    compare = False
    m = re.search(_NUM + r" derniers? trimestres?", t)
    if m:
        n = int(_num(m.group(1)) or 2)
        return PeriodSpec(kind="last_quarters", n=min(max(n, 1), 12)), compare
    if re.search(r"trimestre (precedent|dernier)|dernier trimestre", t):
        return PeriodSpec(kind="previous_quarter"), compare
    if re.search(r"(ce|le) trimestre( en cours)?|trimestre en cours", t) and "precedent" not in t:
        return PeriodSpec(kind="current_quarter"), compare
    m = re.search(_NUM + r" derniers? mois|sur (?:les )?" + _NUM + r" mois", t)
    if m:
        n = int(_num(m.group(1) or m.group(2)) or 3)
        return PeriodSpec(kind="last_months", n=min(max(n, 1), 36)), compare
    if re.search(r"mois (precedent|dernier)|dernier mois", t):
        return PeriodSpec(kind="previous_month"), compare
    if re.search(r"(ce|le) mois( en cours)?|mois en cours", t) and "precedent" not in t:
        return PeriodSpec(kind="current_month"), compare
    m = re.search(_NUM + r" derniers? jours", t)
    if m:
        return PeriodSpec(kind="last_days", n=min(max(int(_num(m.group(1)) or 30), 1), 365)), compare
    m = re.search(_NUM + r" dernieres? semaines?", t)
    if m:
        return PeriodSpec(kind="last_days", n=min(max(int(_num(m.group(1)) or 4) * 7, 1), 365)), compare
    if re.search(r"cette annee|annee en cours|depuis janvier", t):
        return PeriodSpec(kind="current_year"), compare
    return PeriodSpec(), compare


def detect_kpis(t: str) -> list[str]:
    found: list[str] = []
    # priorité aux expressions longues (commandes en retard avant retard)
    consumed = t
    for kpi, pats in sorted(KPI_KEYWORDS, key=lambda kp: -max(len(p) for p in kp[1])):
        for p in pats:
            if re.search(p, consumed):
                if kpi not in found:
                    found.append(kpi)
                consumed = re.sub(p, " ", consumed, count=1)
                break
    # « retard » seul → famille retard
    if "late_rate" in found and not any(k in found for k in ("avg_delay", "otd")):
        found.insert(1, "late_count")
        found.append("avg_delay")
    return [k for k in found if k in CATALOG]


def detect_dimension(t: str) -> str | None:
    for dim, pats in DIM_KEYWORDS:
        if any(re.search(p, t) for p in pats):
            return dim
    return None


def detect_chart(t: str) -> str | None:
    if re.search(r"camembert|pie|secteurs?|donut|repartition", t):
        return "pie"
    if re.search(r"courbe|ligne|line|evolution|tendance", t):
        return "line"
    if re.search(r"tableau (simple|de donnees)|en tableau|sous forme de tableau", t):
        return "table"
    if re.search(r"histogramme|barres?|bar chart|colonnes", t):
        return "bar"
    return None


def detect_having(t: str, default_kpi: str | None) -> list[Having]:
    out: list[Having] = []
    pat = (r"(?:(taux de retard|retards?|otd|ponctualite|taux de livraison complete|livraison complete|"
           r"fiabilite|score de risque|delai moyen|retard moyen)\s+)?"
           r"(depasse(?:nt)?|superieur(?:e)?s? a|plus de|au dessus de|inferieur(?:e)?s? a|moins de|en dessous de|"
           r"sous|<|>|>=|<=)\s*" + _NUM + r"\s*(%|pour cent|j|jours)?")
    for m in re.finditer(pat, t):
        label, op_txt, val, unit = m.group(1), m.group(2), m.group(3), m.group(4)
        # « plus de cinq commandes » est un seuil de volume, pas un seuil de KPI
        tail = t[m.end(): m.end() + 14]
        if re.match(r"\s*(commandes?|lignes?|livraisons?)", tail) and not unit:
            continue
        value = _num(val)
        if value is None:
            continue
        if not unit and not label and default_kpi is None:
            continue
        kpi = _label_to_kpi(label) or default_kpi
        if not kpi:
            continue
        op = ">" if op_txt in {"depasse", "depassent", "plus de", "au dessus de", ">", ">="} or op_txt.startswith(
            ("superieur", "depasse")) else "<"
        if op_txt == ">=":
            op = ">="
        if op_txt == "<=":
            op = "<="
        out.append(Having(kpi=kpi, op=op, value=value))
    return out


def _label_to_kpi(label: str | None) -> str | None:
    if not label:
        return None
    mapping = {"taux de retard": "late_rate", "retard": "late_rate", "retards": "late_rate", "otd": "otd",
               "ponctualite": "otd", "taux de livraison complete": "complete_rate",
               "livraison complete": "complete_rate", "fiabilite": "reliability_index",
               "score de risque": "supplier_risk_score", "delai moyen": "avg_lead_time", "retard moyen": "avg_delay"}
    return mapping.get(label)


def detect_min_orders(t: str) -> int | None:
    m = re.search(r"(?:plus de|superieur(?:e)?s? a|au moins|minimum|ayant au moins|>=?)\s*" + _NUM +
                  r"\s*(?:commandes?|lignes?|livraisons?)", t)
    if not m:
        return None
    n = _num(m.group(1))
    if n is None:
        return None
    strict = bool(re.search(r"plus de|superieur", m.group(0)))
    return int(n) + 1 if strict else int(n)


def detect_top_n(t: str) -> int | None:
    m = re.search(r"\btop\s*(\d+)|\bles\s*(\d+)\s*(?:pires|meilleurs|premiers|principaux)|\b(" + "|".join(NUMBER_WORDS) +
                  r")\s+(?:pires|meilleurs|premiers|principaux)", t)
    if not m:
        return None
    tok = next(g for g in m.groups() if g)
    n = _num(tok)
    return int(n) if n else None


def detect_values(t: str, known_values: dict[str, list[str]] | None) -> list[RowFilter]:
    out: list[RowFilter] = []
    for field, values in (known_values or {}).items():
        for v in values:
            nv = norm(str(v))
            if len(nv) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(nv) + r"(?![a-z0-9])", t):
                out.append(RowFilter(field=field, op="eq", value=str(v)))
                break
    return out


def parse_question(question: str, known_values: dict[str, list[str]] | None = None) -> AnalysisPlan:
    q = sanitize(question)
    t = norm(q)
    base = {"question": q}
    if not t:
        return AnalysisPlan(intent="ambiguous", clarification="La question est vide. Que souhaitez-vous analyser ?", **base)

    notes: list[str] = []
    if INJECTION.search(t):
        return AnalysisPlan(
            intent="unsupported", unsupported_reason=(
                "La question contient une instruction visant à modifier le comportement de l'assistant : "
                "elle est ignorée. Posez une question sur les commandes, fournisseurs ou KPI."),
            notes=["garde:dur"], **base)
    if not UNSUPPORTED.search(t) and not DOMAIN.search(t) and len(t.split()) <= 3:
        return AnalysisPlan(intent="ambiguous", clarification=_clarify(t), **base)
    if UNSUPPORTED.search(t) or not DOMAIN.search(t):
        return AnalysisPlan(
            intent="unsupported", unsupported_reason=(
                "Cette demande n'est pas prise en charge : le Copilot analyse uniquement les données "
                "d'approvisionnement importées (KPI, fournisseurs, commandes, risques) et ne modifie aucune commande."),
            notes=["garde:dur" if UNSUPPORTED.search(t) else "garde:domaine"], **base)

    period, compare = parse_period(t)
    kpis = detect_kpis(t)
    dim = detect_dimension(t)
    filters = detect_values(t, known_values)
    # un nom de fournisseur reconnu ne doit pas déclencher la dimension « fournisseur »
    if filters and dim == "supplier_name" and not re.search(r"par fournisseurs?|chaque fournisseur|des fournisseurs", t):
        dim = None
    having = detect_having(t, kpis[0] if kpis else None)
    min_orders = detect_min_orders(t)
    chart = detect_chart(t)
    top_n = detect_top_n(t)
    common = dict(kpis=kpis, dimension=dim, row_filters=filters, having=having, min_orders=min_orders, period=period,
                  compare_previous=compare, chart_type=chart, top_n=top_n, notes=notes, **base)

    # --- intentions explicites
    if re.search(r"(propose|cree|invente|suggere|definis).{0,30}(indicateur|kpi)|nouvel? (indicateur|kpi)", t):
        return AnalysisPlan(intent="kpi_suggestion", topic=q, **{**common, "kpis": []})
    if re.search(r"quels? (sont les )?(kpi|indicateurs?)|quels? indicateurs?|(kpi|indicateurs?).{0,25}(ajouter|mesurer|suivre|pilot)", t) \
            and not re.search(r"\b(fournisseur|commande)s? .*(taux|par)\b", t):
        return AnalysisPlan(intent="kpi_advice", topic=q, **{**common, "kpis": kpis})
    if re.search(r"\bsi\b.*(livr|retard|decal|arriv)", t) and re.search(_NUM + r"\s*jours?", t):
        days = int(_num(re.search(_NUM + r"\s*jours?", t).group(1)) or 5)
        supplier = filters[0].value if filters and filters[0].field == "supplier_name" else None
        if supplier:
            notes.append("Fournisseur précisé dans la question.")
        return AnalysisPlan(intent="simulation", simulation_days=min(max(days, 1), 120),
                            supplier=str(supplier) if supplier else None,
                            **{**common, "row_filters": [], "dimension": None})
    if re.search(r"synthese|resume|bilan|revue d activite|point (sur|de situation)|etat des lieux", t):
        return AnalysisPlan(intent="summary", **common)
    if re.search(r"relanc|a prioriser|prioris|a traiter en premier|necessit\w* (une |des )?(relance|action|intervention)", t) \
            or re.search(r"quelles? commandes?.{0,30}(risque|urgent|prioritaire|retard|critique|relance)", t):
        return AnalysisPlan(intent="order_list", **common)
    if re.search(r"degrad|se deteriore|baisse de performance|moins fiables?|perdent en fiabilite", t) \
            and re.search(r"fournisseur", t):
        return AnalysisPlan(intent="degradation", **{**common, "dimension": "supplier_name"})
    if re.search(r"point(s)? de blocage|cause|pourquoi|raison(s)? des retards|facteurs?", t):
        return AnalysisPlan(intent="root_cause", **common)
    if re.search(r"anomalie|inhabituel|atypique|incoherent|etrange|valeurs? extremes?", t):
        return AnalysisPlan(intent="anomalies", **common)
    if re.search(r"recommandation|recommande|que faire|quelles? actions?|actions? a mener|conseil", t):
        return AnalysisPlan(intent="recommendations", **common)

    # --- classement
    if re.search(r"quels? fournisseurs?.{0,40}(plus|moins|pire|meilleur|risque)|classement|\btop\b|pires?|meilleurs?|"
                 r"fournisseurs? (a risque|les plus)", t) and dim in (None, "supplier_name"):
        if not kpis:
            kpis = ["late_rate", "late_count"] if re.search(r"retard", t) else (
                ["supplier_risk_score"] if "risque" in t else ["otd", "late_rate"])
        worst_first = not re.search(r"meilleur|plus fiables?|moins de retard|plus ponctuel", t)
        n = []
        if not worst_first:
            n.append("Tri : meilleurs d'abord.")
        return AnalysisPlan(intent="ranking", **{**common, "kpis": kpis, "dimension": "supplier_name",
                                                 "notes": notes + n, "top_n": top_n or 10})

    # --- question de KPI unique ou dashboard
    if re.search(r"dashboard|tableau de bord|graphique|analyse|compar|affiche|montre|evolution|repartition", t) or dim:
        if not kpis:
            if re.search(r"fournisseur", t):
                kpis = ["otd", "late_rate", "avg_delay"]
            else:
                return AnalysisPlan(intent="ambiguous", clarification=_clarify(t), **{**common, "kpis": []})
        split = None
        if period.kind == "last_quarters" and period.n >= 2 and re.search(r"compar|evolution", t) \
                and dim in (None, "supplier_name"):
            dim, split = dim or "supplier_name", "promised_quarter"
        if dim is None and re.search(r"evolution|mensuel|tendance", t):
            dim = "promised_month"
        if compare and dim is None:
            dim = "supplier_name"
        return AnalysisPlan(intent="dashboard", **{**common, "kpis": kpis, "dimension": dim, "split_by": split})

    if kpis:
        if dim or having or min_orders:
            return AnalysisPlan(intent="dashboard", **{**common, "kpis": kpis})
        return AnalysisPlan(intent="kpi_query", **{**common, "kpis": kpis[:4]})

    return AnalysisPlan(intent="ambiguous", clarification=_clarify(t), **common)


def _clarify(t: str) -> str:
    return ("Je n'ai pas pu identifier l'indicateur ou la dimension visés. Précisez par exemple : "
            "« taux de retard par fournisseur », « OTD sur les 3 derniers mois » ou « commandes à relancer ».")

