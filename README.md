# Assistant statistique UEMOA (démo)

Démonstration réalisée par Kokou Hugues Minasseh à partir de données publiques de la BCEAO. Application non officielle, sans lien avec la BCEAO.

**Démo en ligne :** https://uemoa-assistant.streamlit.app

## Ce que fait l'application
1. **Assistant conversationnel en français.** Il répond aux questions sur l'inflation, la politique monétaire, l'inclusion financière et la réglementation bancaire. Il ne répond pas de mémoire : il interroge les données EDEN et dix publications publiques de la BCEAO, et cite la page ou le code de série de chaque information.
2. **Prévision de l'inflation** des huit pays de l'Union, 1 à 12 mois à l'avance, avec quatre modèles testés hors échantillon depuis 2019 (RMSE, test de Diebold-Mariano) et des intervalles à 80 %.
3. **Base de données et pipeline ETL** : les prix EDEN sont chargés dans une base SQLite (pays, séries, observations) par un pipeline avec contrôles qualité et journal, lancé chaque mois par GitHub Actions. L'assistant peut l'interroger en SQL (lecture seule).
4. **Recherche documentaire hybride** : TF-IDF + Transformer multilingue + reclassement par cross-encoder, évaluée sur 40 questions (bon passage en tête : 27,5 % avec TF-IDF seul, 52,5 % avec la chaîne complète).
5. **Exploration des données** de l'IPC par fonction de consommation, avec export CSV.

Détails et limites : voir `METHODE.md` (aussi dans l'onglet « Méthode » de l'application).

## Structure
```
app.py                  interface Streamlit (4 onglets)
core/data.py            lecture de l'IPC dans la base SQLite
core/retrieval.py       recherche TF-IDF, fusion avec le Transformer, reclassement
core/semantic.py        plongements Transformer et cross-encoder (ONNX, fastembed)
core/sql_tool.py        requêtes SQL en lecture seule pour l'assistant
core/assistant.py       boucle d'outils du modèle de langage (API compatible OpenAI)
core/forecast.py        modèles de prévision, backtest, test de Diebold-Mariano
db/schema.sql           modèle de données (tables, vues)
scripts/etl_eden.py     pipeline ETL : extraction EDEN, contrôles, chargement, journal
scripts/fetch_eden.py   téléchargement et mise en forme du tableau EDEN
scripts/build_index.py  découpe des PDF en passages avec numéro de page
scripts/build_embeddings.py  plongements Transformer des passages (une fois)
scripts/run_backtest.py calcul du backtest et des prévisions
eval/                   40 questions de test et comparaison des méthodes de recherche
.github/workflows/      mise à jour mensuelle automatique des données
data/                   base SQLite, passages indexés, plongements, résultats du backtest
tests/                  tests automatiques (pytest)
```

## Lancer en local
```
pip install -r requirements.txt
streamlit run app.py
```
Sans clé d'API, l'assistant passe en mode « recherche seule » et affiche les passages les plus pertinents.

## Mettre à jour les données
Automatique le 12 de chaque mois (GitHub Actions). À la main : `python scripts/etl_eden.py` puis `python scripts/run_backtest.py`.
Pour de nouveaux documents : `python scripts/build_index.py`, `python scripts/build_embeddings.py`, puis `python eval/eval_retrieval.py`.

## Sources
- EDEN, BCEAO : https://edenpub.bceao.int/ (IPC mensuel, extrait le 24 décembre 2026)
- Publications : bceao.int (liens complets dans `scripts/build_index.py` et sous chaque réponse)

## English summary
A French-language demo built on public BCEAO data: a tool-using assistant that answers only from EDEN price data (SQLite database fed by a monthly ETL pipeline with quality checks) and ten public BCEAO publications (hybrid search: TF-IDF, a multilingual Transformer and a cross-encoder re-ranker, evaluated on 40 hand-written questions), with citations; and an inflation forecasting dashboard for the eight UEMOA countries, with honest out-of-sample tests against a naive benchmark. Not affiliated with the BCEAO.
