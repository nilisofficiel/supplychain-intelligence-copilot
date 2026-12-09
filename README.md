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

## Parcours utilisateur

| Page | À quoi elle sert |
| --- | --- |
| 🏠 **Accueil** | L'essentiel en un coup d'œil, un champ « que voulez-vous savoir ? », les 3 étapes pour démarrer. |
| 📊 **Tableaux de bord** | **Choisir** un modèle (Vue d'ensemble, Livraisons & retards, Risque fournisseurs, Commandes à traiter) ou une page blanche ; **personnaliser** (ajouter / déplacer / redimensionner / supprimer des blocs, changer leurs KPI, regroupements, graphiques, périodes) ; **enregistrer** ; **demander une analyse à l'IA** puis l'**épingler** ; voir les **KPI recommandés par l'IA** pour ces données. |
| 💬 **Assistant IA** | Conversation avec suite (« ajoute le retard moyen », « seulement ce trimestre »). |
| 🏭 **Fournisseurs** / 📦 **Commandes** | Scores de risque expliqués, priorités de relance, fiches détaillées. |
| 🚨 **Anomalies & causes**, ✅ **Actions**, 📑 **Rapports** | Signaux, simulation « et si… », suivi des recommandations, exports PDF / Excel / CSV. |
| 📥 **Données**, ❓ **Aide & méthode** | Import contrôlé et qualité ; catalogue de KPI, règles, analyses rejouables. |

## Scénario de démo (5 min)

1. **Accueil** : lire « À retenir », puis cliquer sur une question d'exemple.
2. **Tableaux de bord** : taper « Quels fournisseurs ont le plus de retards ce trimestre ? » → **Épingler**.
3. Ouvrir **💡 KPI recommandés par l'IA** → **Ajouter** « Commandes à risque élevé/critique » ; essayer un nouvel indicateur proposé (validation humaine).
4. Activer **✏️ Personnaliser** : déplacer un bloc, changer un graphique, ajouter « KPI par fournisseur, catégorie… » ; **Enregistrer** sous un nom.
5. **Fournisseurs** puis **Commandes** : score expliqué (facteurs, confiance), priorités de relance.
6. **Rapports** : générer la revue et la télécharger.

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
app.py                  point d'entrée : barre latérale (navigation, filtres, paramètres) + routeur
src/views/              une page = un module (accueil, tableaux de bord, assistant, fournisseurs, commandes…)
src/dashboards.py       modèle de tableau de bord personnalisable (blocs, modèles prêts à l'emploi, sauvegarde)
src/ui.py, src/theme.py composants d'affichage et feuille de style
src/data/               chargement, validation, normalisation, profilage, données synthétiques
src/analytics/          KPI, scoring fournisseurs/commandes, anomalies, causes, simulation
src/ai/                 plan d'analyse, parseur, copilote, recommandation de KPI, nouveaux KPI (gabarits sûrs), LLM
src/reporting/          PDF / Excel / CSV
src/storage.py          SQLite isolé par session (historique, tableaux de bord, actions)
tests/                  pytest (moteurs, IA, stockage, sécurité, tableaux de bord, smoke UI via AppTest)
```

## Limites connues (POC)

- Les KPI personnalisés activés s'enregistrent dans le catalogue du **processus** (global) : acceptable en démo mono-utilisateur.
- Stockage SQLite local (éphémère sur un hébergement gratuit).
- Pas d'authentification : ne pas importer de données confidentielles sur un déploiement public.
