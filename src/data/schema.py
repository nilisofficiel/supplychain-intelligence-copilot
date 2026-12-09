"""Schéma canonique des données d'approvisionnement et alias de colonnes."""

from __future__ import annotations

import re
import unicodedata

# colonne canonique -> (type, obligatoire, libellé)
CANONICAL: dict[str, tuple[str, bool, str]] = {
    "order_id": ("str", True, "Numéro de commande"),
    "line_id": ("str", False, "Ligne de commande"),
    "supplier_id": ("str", False, "Identifiant fournisseur"),
    "supplier_name": ("str", True, "Fournisseur"),
    "order_date": ("date", True, "Date de commande"),
    "promised_date": ("date", True, "Date de livraison promise"),
    "confirmation_date": ("date", False, "Date de confirmation fournisseur"),
    "confirmed": ("bool", False, "Commande confirmée"),
    "actual_delivery_date": ("date", False, "Date de réception réelle"),
    "qty_ordered": ("float", True, "Quantité commandée"),
    "qty_received": ("float", False, "Quantité reçue"),
    "unit_price": ("float", False, "Prix unitaire"),
    "status": ("str", False, "Statut"),
    "criticality": ("str", False, "Criticité"),
    "category": ("str", False, "Catégorie"),
    "country": ("str", False, "Pays fournisseur"),
    "delay_reason": ("str", False, "Motif de retard déclaré"),
    "delay_attribution": ("str", False, "Imputabilité du retard"),
    "blocked": ("bool", False, "Commande bloquée"),
    "reminders_count": ("float", False, "Nombre de relances"),
}

REQUIRED = [c for c, (_, req, _) in CANONICAL.items() if req]

ALIASES: dict[str, list[str]] = {
    "order_id": ["order_id", "orderid", "order_number", "order_no", "po", "po_number", "po_id",
                 "n_commande", "no_commande", "num_commande", "numero_commande", "id_commande", "commande"],
    "line_id": ["line_id", "line", "line_no", "line_number", "n_ligne", "num_ligne", "ligne", "poste"],
    "supplier_id": ["supplier_id", "vendor_id", "id_fournisseur", "code_fournisseur", "supplier_code"],
    "supplier_name": ["supplier_name", "supplier", "vendor", "vendor_name", "fournisseur", "nom_fournisseur",
                      "raison_sociale"],
    "order_date": ["order_date", "date_commande", "date_de_commande", "created_at", "date_creation", "po_date"],
    "promised_date": ["promised_date", "promise_date", "due_date", "delivery_date_promised", "expected_date",
                      "date_promise", "date_livraison_promise", "date_livraison_prevue", "date_prevue",
                      "date_de_livraison_promise", "date_de_livraison_prevue", "date_de_livraison_souhaitee",
                      "date_de_promesse", "date_promesse",
                      "date_echeance", "echeance", "date_livraison_confirmee"],
    "confirmation_date": ["confirmation_date", "date_confirmation", "confirmed_on", "ack_date"],
    "confirmed": ["confirmed", "is_confirmed", "confirmee", "confirmation", "confirme", "ar_recu"],
    "actual_delivery_date": ["actual_delivery_date", "actual_date", "received_date", "delivery_date",
                             "date_reception", "date_reelle", "date_livraison_reelle", "date_livraison",
                             "date_de_reception"],
    "qty_ordered": ["qty_ordered", "quantity_ordered", "quantity", "qty", "qte_commandee", "quantite_commandee",
                    "quantite", "qte"],
    "qty_received": ["qty_received", "quantity_received", "received_qty", "qte_recue", "quantite_recue",
                     "quantite_receptionnee"],
    "unit_price": ["unit_price", "price", "prix_unitaire", "pu", "prix"],
    "status": ["status", "statut", "etat", "order_status", "statut_commande"],
    "criticality": ["criticality", "criticite", "priority", "priorite", "criticality_level", "abc"],
    "category": ["category", "categorie", "famille", "family", "type_commande", "commodity"],
    "country": ["country", "pays"],
    "delay_reason": ["delay_reason", "motif_retard", "motif_de_retard", "cause_retard", "reason"],
    "delay_attribution": ["delay_attribution", "imputabilite", "imputabilite_retard", "responsable_retard",
                          "delay_owner"],
    "blocked": ["blocked", "is_blocked", "bloquee", "bloque", "blocage"],
    "reminders_count": ["reminders_count", "nb_relances", "relances", "reminders", "nombre_relances"],
}


def normalize_header(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.strip().lower()).strip("_")
    return s


_ALIAS_LOOKUP: dict[str, str] = {}
for _canon, _aliases in ALIASES.items():
    for _a in _aliases:
        _ALIAS_LOOKUP.setdefault(normalize_header(_a), _canon)


def detect_columns(columns: list[str]) -> tuple[dict[str, str], list[str]]:
    """Retourne (mapping canonique -> colonne source, colonnes non reconnues)."""
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for col in columns:
        canon = _ALIAS_LOOKUP.get(normalize_header(col))
        if canon and canon not in mapping:
            mapping[canon] = col
        else:
            unmapped.append(col)
    return mapping, unmapped


STATUS_SYNONYMS = {
    "open": ["open", "ouvert", "ouverte", "en cours", "in progress", "pending", "en attente", "partiel",
             "partielle", "partial", "partially received", "a livrer", "non soldee", "non solde"],
    "closed": ["closed", "ferme", "fermee", "solde", "soldee", "livre", "livree", "delivered", "received",
               "recu", "recue", "complete", "termine", "terminee", "cloture", "cloturee"],
    "cancelled": ["cancelled", "canceled", "annule", "annulee", "cancel", "supprime", "supprimee"],
}

CRITICALITY_SYNONYMS = {
    "high": ["high", "haute", "haut", "critique", "critical", "a", "elevee", "eleve", "urgent", "1"],
    "medium": ["medium", "moyenne", "moyen", "importante", "important", "b", "normale", "2"],
    "low": ["low", "basse", "bas", "faible", "standard", "c", "3", "mineure"],
}

TRUE_VALUES = {"1", "true", "vrai", "oui", "yes", "y", "o", "x", "confirmee", "confirme", "confirmed"}
FALSE_VALUES = {"0", "false", "faux", "non", "no", "n", "", "nan", "none", "nat"}

# Imputabilités qui NE comptent PAS comme retard fournisseur (CDC §4.5 règle 4).
NON_SUPPLIER_ATTRIBUTIONS = {
    "client", "internal", "interne", "logistique", "transport", "transporteur", "force majeure",
    "force_majeure", "douane", "customs", "carrier", "changement client", "modification client",
}

CRITICALITY_LABELS = {"high": "Critique", "medium": "Importante", "low": "Standard"}
STATUS_LABELS = {"open": "Ouverte", "closed": "Clôturée", "cancelled": "Annulée"}
