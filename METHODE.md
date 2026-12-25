## Ce que fait cette démo

**1. Assistant conversationnel.** Il répond en français à partir de deux sources seulement :
- l'indice des prix à la consommation mensuel d'EDEN (8 pays et l'Union, 13 fonctions de consommation, janvier 2000 à octobre 2026) ;
- dix publications publiques de la BCEAO : quatre communiqués du Comité de Politique Monétaire, les Rapports sur la politique monétaire de juin et décembre 2026, le rapport sur les prix 2025, le rapport sur l'inclusion financière 2024, les textes d'application de la loi bancaire et le bulletin mensuel des statistiques de septembre 2026.

Le modèle de langage ne répond pas de mémoire. Il appelle des outils : une recherche dans les passages des documents, une requête sur les données EDEN, et les prévisions du modèle ci-dessous. Chaque réponse cite le document et la page, ou le code de la série EDEN. S'il ne trouve rien, il le dit.

**2. Prévision de l'inflation.** Glissement annuel de l'IPC, 1 à 12 mois à l'avance, pour chaque pays. Quatre modèles :
- *Naïf* : l'inflation reste au niveau du dernier mois.
- *AR saisonnier* : régression sur les variations mensuelles de l'indice (3 retards et effets mensuels), un modèle par pays, fenêtre de 10 ans.
- *Boosting* : gradient boosting entraîné sur les huit pays ensemble, un modèle par horizon. Variables : inflation passée, inflation alimentaire, inflation de l'Union, mois.
- *Combinaison* : moyenne de l'AR saisonnier et du boosting.

Test : origine glissante mensuelle depuis janvier 2019, seules les données passées sont utilisées à chaque origine. Comparaison par RMSE et par le test de Diebold-Mariano. Les intervalles à 80 % viennent des erreurs passées à chaque horizon.

## Limites connues
- L'inflation calculée à partir des indices EDEN peut s'écarter des chiffres officiels. Exemple : au troisième trimestre 2026, l'indice « Ensemble UMOA » d'EDEN donne 1,3 % en glissement annuel, le communiqué du CPM du 2 décembre 2026 indique 1,5 %.
- Le modèle de prévision n'utilise que les prix. Un modèle de production ajouterait les cours du pétrole et des produits alimentaires, la pluviométrie, le taux de change et les agrégats monétaires (tableaux EDEN 23, 29, 31).
- La recherche documentaire est lexicale (TF-IDF). Une version de production utiliserait des représentations sémantiques hébergées en interne.

## Vers une version de production
- Données chargées automatiquement depuis EDEN (ETL planifié), contrôles de qualité et journal des mises à jour.
- Modèle de langage hébergé en interne pour garder les données à la Banque, journal des questions et évaluation régulière des réponses.
- Extensions : supervision bancaire (lecture des rapports des établissements), détection de fraude sur les paiements, tableaux de bord décisionnels.

Code source : github.com/Hugues-hash. Auteur : Kokou Hugues Minasseh.
