## Ce que fait cette démo

**1. Assistant conversationnel.** Il répond en français à partir de deux sources seulement :
- l'indice des prix à la consommation mensuel d'EDEN (8 pays et l'Union, 13 fonctions de consommation, janvier 2000 à octobre 2026) ;
- dix publications publiques de la BCEAO : quatre communiqués du Comité de Politique Monétaire, les Rapports sur la politique monétaire de juin et décembre 2026, le rapport sur les prix 2025, le rapport sur l'inclusion financière 2024, les textes d'application de la loi bancaire et le bulletin mensuel des statistiques de septembre 2026.

Le modèle de langage ne répond pas de mémoire. Il appelle des outils : une recherche dans les passages des documents, une série EDEN, une requête SQL en lecture seule sur la base des prix (classements, moyennes, comparaisons entre pays), et les prévisions du modèle ci-dessous. Chaque réponse cite le document et la page, le code de la série EDEN ou la requête SQL. S'il ne trouve rien, il le dit.

**2. Base de données et pipeline ETL.** Les prix sont stockés dans une base SQLite (schéma dans `db/schema.sql`) : tables `pays`, `series` et `observations`, plus deux vues, `v_ipc` et `v_inflation` (glissement annuel calculé en SQL). Le pipeline `scripts/etl_eden.py` :
- *extrait* le tableau 20 d'EDEN ;
- *met en forme* une ligne par série et par mois ;
- *contrôle* les données. Contrôles bloquants : doublons, pays inconnu, saut de plus de 25 % en un mois de l'indice global. Contrôles signalés sans bloquer : les valeurs 0 d'EDEN (12, traitées comme manquantes) et les sauts de plus de 25 % dans les sous-indices (21, souvent des changements de base ou des frais de scolarité) ;
- *charge* par mise à jour incrémentale : les nouveaux mois sont ajoutés, les valeurs révisées par EDEN sont mises à jour ;
- *journalise* chaque exécution dans la table `chargements` (lignes lues, ajoutées, révisées, statut, message d'erreur).

Il tourne le 12 de chaque mois sur GitHub Actions (`.github/workflows/etl-mensuel.yml`). Si de nouveaux mois arrivent, le backtest des prévisions est relancé et le tout est enregistré dans le dépôt.

**3. Recherche documentaire.** Les dix publications sont découpées en 654 passages d'environ 170 mots, avec leur numéro de page. Une question passe par trois étapes :
- TF-IDF (mots et groupes de lettres) et un Transformer multilingue (`paraphrase-multilingual-MiniLM-L12-v2`, plongements de phrases) notent chacun tous les passages. Ce modèle lit au plus 128 tokens, donc chaque passage est découpé en fenêtres de 70 mots qui se chevauchent, et un passage prend la note de sa meilleure fenêtre ;
- les deux classements sont fusionnés (reciprocal rank fusion) ;
- un cross-encoder multilingue (`bge-reranker-v2-m3`, quantifié en int8) relit la question avec chacun des 12 meilleurs passages et les reclasse.

Les modèles tournent sur processeur via ONNX (bibliothèque fastembed), sans GPU ni service payant. Si les modèles ne peuvent pas être chargés, la recherche revient au TF-IDF seul.

*Évaluation.* J'ai écrit 40 questions à la main, chacune à partir d'un passage tiré au hasard, en d'autres mots que ceux du texte. Le but est de retrouver ce passage parmi les 654 (`eval/eval_retrieval.py`) :

| Méthode | Bon passage en 1re position | Dans les 5 premiers | Dans les 10 premiers | MRR |
|---|---|---|---|---|
| TF-IDF seul | 27,5 % | 65,0 % | 80,0 % | 0,44 |
| Transformer seul | 27,5 % | 47,5 % | 57,5 % | 0,38 |
| Fusion TF-IDF + Transformer | 27,5 % | 65,0 % | 82,5 % | 0,45 |
| Fusion + reclassement (utilisé dans l'application) | 52,5 % | 77,5 % | 85,0 % | 0,64 |

Lecture : le Transformer seul fait moins bien que le TF-IDF sur ces documents, riches en chiffres, en sigles et en noms propres. La fusion n'apporte presque rien. C'est le reclassement par le cross-encoder qui fait la différence : le bon passage arrive en tête presque deux fois plus souvent. Le coût est d'environ 3 secondes par recherche sur un processeur à 2 cœurs. Limite : 40 questions, écrites par une seule personne, avec un seul bon passage par question, alors qu'un autre passage peut parfois répondre aussi.

**4. Prévision de l'inflation.**

Glissement annuel de l'IPC, 1 à 12 mois à l'avance, pour chaque pays. Quatre modèles :
- *Naïf* : l'inflation reste au niveau du dernier mois.
- *AR saisonnier* : régression sur les variations mensuelles de l'indice (3 retards et effets mensuels), un modèle par pays, fenêtre de 10 ans.
- *Boosting* : gradient boosting entraîné sur les huit pays ensemble, un modèle par horizon. Variables : inflation passée, inflation alimentaire, inflation de l'Union, mois.
- *Combinaison* : moyenne de l'AR saisonnier et du boosting.

Test : origine glissante mensuelle depuis janvier 2019, seules les données passées sont utilisées à chaque origine. Comparaison par RMSE et par le test de Diebold-Mariano. Les intervalles à 80 % viennent des erreurs passées à chaque horizon.

## Limites connues
- L'inflation calculée à partir des indices EDEN peut s'écarter des chiffres officiels. Exemple : au troisième trimestre 2026, l'indice « Ensemble UMOA » d'EDEN donne 1,3 % en glissement annuel, le communiqué du CPM du 2 décembre 2026 indique 1,5 %.
- Le modèle de prévision n'utilise que les prix. Un modèle de production ajouterait les cours du pétrole et des produits alimentaires, la pluviométrie, le taux de change et les agrégats monétaires (tableaux EDEN 23, 29, 31).
- La base SQLite convient à une démo. En production, la même structure irait dans un SGBD serveur (PostgreSQL ou Oracle), avec des droits d'accès par profil.
- GitHub Actions doit pouvoir joindre EDEN. Si le site refuse la connexion, l'exécution échoue, apparaît en rouge dans l'onglet Actions et rien n'est chargé.

## Vers une version de production
- Brancher le pipeline sur les autres tableaux d'EDEN (monnaie, taux, commerce extérieur) avec les mêmes contrôles.
- Constituer un jeu de questions plus large avec les équipes métier, et ajuster le Transformer (fine-tuning) sur ces questions.
- Modèle de langage hébergé en interne pour garder les données à la Banque, journal des questions et évaluation régulière des réponses.
- Extensions : supervision bancaire (lecture des rapports des établissements), détection de fraude sur les paiements, tableaux de bord décisionnels.

Code source : github.com/Hugues-hash. Auteur : Kokou Hugues Minasseh.
