"""Navigation : libellé, sous-titre explicatif de chaque page."""

from __future__ import annotations

HOME = "🏠 Accueil"
DASH = "📊 Tableaux de bord"
ASSISTANT = "💬 Assistant IA"
SUPPLIERS = "🏭 Fournisseurs"
ORDERS = "📦 Commandes"
ANOMALIES = "🚨 Anomalies & causes"
ACTIONS = "✅ Actions"
REPORTS = "📑 Rapports"
DATA = "📥 Données"
HELP = "❓ Aide & méthode"

NAV: list[tuple[str, str]] = [
    (HOME, "Commencer ici"),
    (DASH, "Choisir, modifier, interroger"),
    (ASSISTANT, "Discuter avec l'IA"),
    (SUPPLIERS, "Qui est fiable, qui est à risque"),
    (ORDERS, "Quoi relancer en priorité"),
    (ANOMALIES, "Signaux, causes, simulation"),
    (ACTIONS, "Recommandations et suivi"),
    (REPORTS, "Exports PDF, Excel, CSV"),
    (DATA, "Importer et contrôler"),
    (HELP, "KPI, règles, historique"),
]
PAGES = [p for p, _ in NAV]
