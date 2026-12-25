# Assistant statistique UEMOA (démo)

Démonstration réalisée par Kokou Hugues Minasseh à partir de données publiques de la BCEAO. Application non officielle, sans lien avec la BCEAO.

**Démo en ligne :** https://uemoa-assistant.streamlit.app

## Ce que fait l'application
1. **Assistant conversationnel en français.** Il répond aux questions sur l'inflation, la politique monétaire, l'inclusion financière et la réglementation bancaire. Il ne répond pas de mémoire : il interroge les données EDEN et dix publications publiques de la BCEAO, et cite la page ou le code de série de chaque information.
2. **Prévision de l'inflation** des huit pays de l'Union, 1 à 12 mois à l'avance, avec quatre modèles testés hors échantillon depuis 2019 (RMSE, test de Diebold-Mariano) et des intervalles à 80 %.
3. **Exploration des données** de l'IPC par fonction de consommation, avec export CSV.

Détails et limites : voir `METHODE.md` (aussi dans l'onglet « Méthode » de l'application).

## Structure
```
app.py                  interface Streamlit (4 onglets)
core/data.py            chargement et préparation de l'IPC EDEN
core/retrieval.py       recherche TF-IDF dans les passages des publications
core/assistant.py       boucle d'outils du modèle de langage (API compatible OpenAI)
core/forecast.py        modèles de prévision, backtest, test de Diebold-Mariano
scripts/build_index.py  découpe des PDF en passages avec numéro de page
scripts/run_backtest.py calcul du backtest et des prévisions (une fois)
data/                   IPC EDEN (CSV), passages indexés, résultats du backtest
tests/                  tests automatiques (pytest)
```

## Lancer en local
```
pip install -r requirements.txt
streamlit run app.py
```
Sans clé d'API, l'assistant passe en mode « recherche seule » et affiche les passages les plus pertinents.

## Mettre à jour les données
1. Télécharger l'IPC mensuel depuis EDEN (tableau prédéfini 20) : lancer `python scripts/fetch_eden.py 10 2026` (mois et année de fin).
2. `python scripts/build_index.py` puis `python scripts/run_backtest.py`.

## Sources
- EDEN, BCEAO : https://edenpub.bceao.int/ (IPC mensuel, extrait le 24 décembre 2026)
- Publications : bceao.int (liens complets dans `scripts/build_index.py` et sous chaque réponse)

## English summary
A French-language demo built on public BCEAO data: a tool-using assistant that answers only from EDEN price data and ten public BCEAO publications, with citations; and an inflation forecasting dashboard for the eight UEMOA countries, with honest out-of-sample tests against a naive benchmark. Not affiliated with the BCEAO.
