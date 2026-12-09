# SupplyChain Intelligence Copilot (POC)

Copilote d'aide à la décision pour le service Achats & Approvisionnement (POC Cailabs, v1.0).
Python · Streamlit · Pandas · Plotly. **Données exclusivement synthétiques.**

> Principe d'architecture : le LLM comprend la question, le **moteur Python déterministe calcule**, l'IA explique.
> Aucun chiffre n'est inventé : une reformulation LLM contenant un nombre absent des faits calculés est rejetée.

## Lancer

```bash
# Docker (recommandé)
docker build -t sci-copilot .
docker run -p 8501:8501 sci-copilot        # http://localhost:8501

# ou en local
pip install -r requirements.txt
streamlit run app.py
```

Tests : `pip install -r requirements-dev.txt && pytest --cov=src` · Lint : `ruff check src tests app.py`.

## Scénario de démo (5 min)

1. **Données** : jeu synthétique préchargé (1 038 lignes, 25 fournisseurs) ou import CSV/Excel → rapport de qualité, corrections tracées.
2. **Vue d'ensemble** : OTD, retards, commandes ouvertes, fournisseurs à risque.
3. **AI Copilot** : « Analyse les retards par fournisseur », « Quels fournisseurs ont le plus fort risque ? »,
   « Compare le taux de retard de ce trimestre avec le trimestre précédent » puis « plus de cinq commandes ».
4. **Dashboard Builder** : choisir KPI / dimension / période, sauvegarder, rejouer.
5. **Fournisseurs / Commandes** : Supplier Risk Score expliqué (facteurs, confiance), Order Risk Score priorisé.
6. **Anomalies & causes**, **Actions & alertes** (suivi avec historique), **Rapports** (PDF / Excel / CSV).

Scénarios injectés dans les données : dégradation progressive (AlpesMétal), brutale (ElectroSud), amélioration (NanoFab),
fournisseur à 2 commandes seulement (Startup Photonix → « données insuffisantes »), doublon exact, date incohérente.

## Fiabilité des chiffres

- 26 KPI dans un catalogue versionné (`src/analytics/kpi_engine.py`), règles de calcul du cahier des charges §4.5 :
  lignes annulées exclues, ligne non échue jamais « en retard », retard non imputable au fournisseur exclu et compté,
  seuil minimal d'observations (`value=None` en dessous, jamais un % trompeur).
- Supplier Risk Score (40/25/20/15, niveaux faible/modéré/élevé/critique) avec rétrécissement vers la moyenne du portefeuille
  et niveau de confiance ; Order Risk Score à 6 facteurs configurables + règles de priorité.
- Anomalies : règles, IQR, z-score, comparaisons de fenêtres, Isolation Forest (si n ≥ 300, graine fixe).
- Causes racines : test de proportions + écart minimal, toujours accompagné de « association ≠ cause ».
- La prédiction ML est hors périmètre POC (affichée comme telle).

## IA

- Analyseur de questions **local à règles** par défaut (déterministe, sans clé).
- LLM optionnel (API compatible OpenAI) : variables `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (voir `.env.example`)
  ou saisie dans l'interface (non enregistrée). Seuls la question et le catalogue de KPI sont envoyés, jamais de lignes.
- Sortie du LLM = `AnalysisPlan` validé par Pydantic (`extra="forbid"`, KPI/dimensions en liste blanche), repli sur les règles.
- Protections : pas de SQL libre, pas d'exécution de code, garde anti-injection, requêtes hors périmètre refusées.

## Structure

```text
app.py                  interface Streamlit (10 pages)
src/data/               chargement, validation, normalisation, profilage, données synthétiques
src/analytics/          KPI, scoring fournisseurs/commandes, anomalies, causes, simulation
src/ai/                 plan d'analyse, parseur, dashboard builder, copilote, recommandations, LLM
src/reporting/          PDF / Excel / CSV
src/storage.py          SQLite isolé par session (historique, dashboards, actions)
tests/                  pytest (moteurs, IA, stockage, sécurité, smoke UI)
```

## Limites connues (POC)

- Les KPI personnalisés activés s'enregistrent dans le catalogue du **processus** (global) : acceptable en démo mono-utilisateur.
- Stockage SQLite local (éphémère sur un hébergement gratuit).
- Pas d'authentification : ne pas importer de données confidentielles sur un déploiement public.
