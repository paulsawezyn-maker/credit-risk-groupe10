# Prédire le défaut de paiement sur cartes de crédit

Du score de risque à la décision bancaire : un modèle XGBoost interprétable, calibré et relié à la perte attendue.

---

# 1. Informations sur le projet

- **Titre du projet :** Prédire le défaut de paiement sur cartes de crédit
- **Nom du groupe :** Groupe 10
- **Membres du groupe :**
  - Aloys Dargirolle
  - Paul Sawezyn
  - Logan Dzoungou
  - Mariette Moukoko
- **Nom du cours :** L'IA dans la finance (Introduction to Machine Learning), M2 Ingénierie Financière
- **Instructeurs :** Nicolas De Roux & Mohamed El Fakir
- **Date de soumission :** 6 décembre 2026

---

# 2. Description du projet

Une banque qui émet des cartes de crédit prête de l'argent sans garantie : quand un client fait défaut, elle perd en moyenne 45 % de l'encours (LGD réglementaire de Bâle pour une créance non garantie). Anticiper le défaut **un mois à l'avance** lui permet d'agir avant la perte : réduire un plafond, bloquer de nouveaux achats, contacter le client, et provisionner correctement.

Le projet construit un modèle de **probabilité de défaut (PD)** à partir de 6 mois d'historique de 30 000 clients d'une banque taïwanaise (2005). Au-delà de la performance prédictive, il traite les questions qu'une banque se pose réellement : les probabilités sont-elles fiables ? à partir de quel niveau de risque faut-il agir ? combien la banque peut-elle s'attendre à perdre ? le modèle est-il explicable et non discriminatoire ?

Cela intéresse les équipes risque de crédit (octroi et suivi des encours), les équipes de provisionnement et le régulateur.

---

# 3. Objectif du projet

- **Prédire**, pour chaque client, la probabilité qu'il fasse défaut le mois suivant (octobre 2005).
- **Transformer** cette probabilité en décision, avec un seuil fixé selon le coût d'un défaut non détecté par rapport à celui d'une fausse alerte.
- **Estimer** la perte attendue du portefeuille (EL = PD × LGD × EAD).

Une solution réussie : un modèle qui **classe** bien les clients (AUC nettement supérieure à la référence linéaire), dont les **probabilités sont calibrées** (le taux de défaut observé suit la PD prédite), **explicable** client par client, et qui n'utilise pas de variable protégée.

---

# 4. Définition de la tâche

- **Type de tâche :** classification binaire supervisée, avec sortie probabiliste
- **Variables d'entrée :** plafond de crédit, âge, éducation, statut marital, statut de paiement, montant des relevés et montant remboursé sur 6 mois, plus 10 variables métier créées (voir section 6). La variable `SEX` est exclue du modèle final.
- **Variable cible :** `DEFAULT` (1 = défaut de paiement le mois suivant)
- **Métriques d'évaluation :** AUC (principale), Gini, KS, score de Brier, rappel, précision, F1, coût de décision, et perte attendue comparée à la perte observée

---

# 5. Description du dataset

## Vue d'ensemble

- **Nombre d'observations :** 30 000 clients (un client = une ligne)
- **Nombre de variables :** 23 variables explicatives + la cible
- **Variable cible :** `default payment next month` (renommée `DEFAULT`)
- **Source :** Yeh, I. C. & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2). [UCI Machine Learning Repository n°350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Description des variables

| Variable | Description | Type |
|---|---|---|
| `LIMIT_BAL` | Plafond de crédit accordé (NT$), individuel et familial | Numérique |
| `SEX` | 1 = homme, 2 = femme (exclue du modèle final) | Catégorielle |
| `EDUCATION` | 1 = master/doctorat, 2 = licence, 3 = lycée, 4 = autres | Ordinale |
| `MARRIAGE` | 1 = marié(e), 2 = célibataire, 3 = autres | Catégorielle |
| `AGE` | Âge en années | Numérique |
| `PAY_1` … `PAY_6` | Statut de paiement de septembre (1) à avril (6) : -2 = pas de consommation, -1 = payé en totalité, 0 = paiement minimum, 1 à 8 = retard de 1 à 8 mois | Ordinale |
| `BILL_AMT1` … `BILL_AMT6` | Montant du relevé, de septembre à avril (NT$) | Numérique |
| `PAY_AMT1` … `PAY_AMT6` | Montant remboursé, de septembre à avril (NT$) | Numérique |

## Variable cible

`DEFAULT` vaut 1 si le client fait défaut sur son paiement d'octobre 2005, et 0 sinon. Le modèle prédit la **probabilité** que `DEFAULT = 1`.

## Types de données

Données tabulaires en coupe transversale : 14 variables numériques continues (plafond, âge, montants), 6 variables ordinales (statuts de paiement), 3 variables catégorielles (sexe, éducation, statut marital). Aucune variable texte ni série temporelle à proprement parler : chaque client est observé sur la même fenêtre de 6 mois.

## Distribution des données

- **Classes déséquilibrées :** 22,1 % de défauts (6 636 clients) contre 77,9 % de non-défauts.
- **Montants très asymétriques :** plafond médian de 140 000 NT$ pour un maximum de 1 000 000 ; relevés et remboursements à queue lourde.
- **Statut de paiement très discriminant :** 13 % de défaut pour un client à jour en septembre, 69 % avec 2 mois de retard.
- **Démographie peu discriminante :** écarts de quelques points autour de 22 %.

## Qualité des données

- Aucune valeur manquante.
- 35 doublons (comptes inactifs au profil identique, 0,1 % des données) : conservés car ils peuvent correspondre à des clients distincts.
- Codes non documentés : `EDUCATION` ∈ {0, 5, 6} (345 clients) et `MARRIAGE` = 0 (54 clients), regroupés dans « autres ».
- Relevés négatifs (trop-perçus) et relevés supérieurs au plafond : économiquement plausibles, conservés.
- Le code « retard de 1 mois » n'apparaît quasiment jamais d'août à avril : incohérence connue du dataset, signalée.

---

# 6. Prétraitement des données

| Étape | Pourquoi |
|---|---|
| Renommage `PAY_0` → `PAY_1` et de la cible en `DEFAULT` | Aligner les indices des statuts, relevés et remboursements (1 = septembre) |
| Regroupement des codes non documentés en « autres » | Éviter des catégories minuscules au sens inconnu |
| Découpage 80/20 **stratifié**, `random_state = 42` | Garder 22 % de défauts dans chaque jeu ; le test (6 000 clients) n'est utilisé qu'à la toute fin. Un découpage aléatoire est légitime : un client = une ligne, même période d'observation pour tous. |
| Standardisation des variables numériques et encodage one-hot des catégorielles, **dans un pipeline** | Nécessaire pour la régression logistique et le réseau de neurones ; ré-appris sur chaque pli de validation croisée, donc aucune fuite |
| **Feature engineering : 10 variables métier** | Les montants bruts sont redondants (corrélés entre eux à 0,80-0,95) et peu informatifs en valeur absolue ; un analyste crédit raisonne en ratios et en historique |
| Exclusion de `SEX` | Variable protégée ; la retirer ne change pas l'AUC (0,789 dans les deux cas) |
| **Pas de rééquilibrage** des classes | La pondération et SMOTE n'améliorent pas l'AUC et dégradent la calibration (Brier 0,140 → 0,190) ; le déséquilibre est traité par le choix du seuil |

Les variables créées (`src/features.py`) : nombre de mois en retard, retard maximum, nombre de mois inactifs, taux d'utilisation du plafond (septembre, moyen, maximum), tendance du relevé, part du relevé remboursée (septembre, moyenne), nombre de mois sans remboursement malgré une dette.

---

# 7. Approche de modélisation

## Modèles retenus

- **Modèle naïf** (prédit toujours « pas de défaut ») : plancher de référence.
- **Régression logistique** : modèle standard du scoring bancaire, linéaire et interprétable.
- **Random Forest** : moyenne de nombreux arbres indépendants, robuste au bruit.
- **XGBoost** : gradient boosting, chaque arbre corrige les erreurs des précédents. **Modèle final.**
- **Réseau de neurones (MLP)** : perceptron multicouche (64-32-16 neurones).

## Stratégie de modélisation

- Démarche du plus simple au plus complexe : référence naïve, régression logistique sur les variables brutes, puis ajout des variables métier et des modèles non linéaires.
- Tous les choix (variables, rééquilibrage, hyperparamètres, variable `SEX`) sont faits par **validation croisée stratifiée à 5 plis** sur le jeu d'entraînement uniquement.
- Hyperparamètres optimisés par **recherche aléatoire** (25 combinaisons par modèle, critère AUC), enregistrés dans `reports/best_params.json`.
- Le **seuil de décision** est choisi en minimisant un coût métier sur les prédictions hors échantillon du train, puis appliqué tel quel au test.

## Métriques d'évaluation

- **AUC** (principale) : capacité à classer un client défaillant comme plus risqué qu'un client sain, indépendamment du seuil. Adaptée au déséquilibre, contrairement à l'accuracy (un modèle naïf obtient 78 % d'accuracy).
- **Gini** (= 2 × AUC − 1) et **KS** : standards du scoring bancaire.
- **Score de Brier** : fiabilité des probabilités, indispensable pour provisionner.
- **Rappel, précision, F1** : qualité de la décision à un seuil donné.
- **Coût de décision** : un défaut non détecté coûte 3 fois une fausse alerte (hypothèse centrale ; sensibilité testée de 2 à 10).
- **Perte attendue** (PD × 45 % × relevé de septembre) comparée à la perte observée.

## Résultats principaux (jeu de test, 6 000 clients)

| Modèle | AUC test | AUC validation croisée | Gini | KS | Brier |
|---|---|---|---|---|---|
| **XGBoost** | **0,785** | 0,789 | 0,569 | 0,434 | 0,134 |
| Random Forest | 0,780 | 0,788 | 0,559 | 0,426 | 0,135 |
| Réseau de neurones | 0,768 | 0,779 | 0,537 | 0,408 | 0,137 |
| Régression logistique | 0,750 | 0,763 | 0,500 | 0,392 | 0,142 |

- Variables métier : +3,6 points d'AUC pour la régression logistique (0,727 → 0,763 en validation croisée).
- Seuil optimal de 25 % (égal au seuil théorique 1/(1+3)) : 61 % des défauts détectés au lieu de 37 % au seuil de 50 %, et un coût réduit de 13 % (par rapport au seuil de 50 %) et de 40 % (par rapport à l'absence de modèle).
- Perte attendue prédite de 29,8 M NT$ contre 30,3 M NT$ observés (écart de 1,6 %).
- Interprétation SHAP : statut de paiement de septembre en tête, puis deux variables créées (nombre de mois en retard, retard maximum).

---

# 8. Structure du dépôt

```
credit_risk/
├── data/
│   ├── raw/                 # fichier Excel UCI (téléchargé automatiquement par src/data.py)
│   └── processed/           # données nettoyées, index du jeu de test
├── notebooks/
│   ├── 01_exploration.ipynb           # qualité, cible, facteurs de risque, corrélations
│   ├── 02_modelisation.ipynb          # feature engineering, rééquilibrage, optimisation, variable SEX
│   └── 03_evaluation_decision.ipynb   # test, calibration, SHAP, seuil par les coûts, perte attendue
├── selected_approach/
│   └── modele_final.ipynb             # approche retenue seule : XGBoost final, seuil, perte attendue
├── src/
│   ├── config.py            # chemins et constantes
│   ├── data.py              # téléchargement, chargement, nettoyage
│   ├── features.py          # variables métier, découpage train/test
│   ├── models.py            # pipelines, validation croisée, espaces d'hyperparamètres
│   ├── evaluation.py        # métriques, coût de décision, classes de risque, perte attendue
│   └── viz.py               # style graphique commun
├── reports/
│   ├── figures/             # les 17 figures utilisées dans les notebooks et les slides
│   └── *.csv, *.json        # résultats de validation croisée, métriques de test, hyperparamètres
├── docs/
│   └── Presentation_Risque_Credit.pdf   # slides de la soutenance (10 slides)
├── requirements.txt
└── README.md
```

Rôle de chaque dossier :

- **`notebooks/`** : la démarche complète, avec les explorations et les comparaisons qui justifient chaque choix (variables, rééquilibrage, modèles, hyperparamètres, seuil).
- **`selected_approach/`** : l'approche retenue seule, de bout en bout et sans les comparaisons : entraînement du XGBoost final, performance sur le test, seuil de décision et perte attendue. C'est le notebook à lire pour voir le modèle final en quelques minutes.
- **`src/`** *(dossier ajouté au modèle)* : le code réutilisable en scripts `.py`, appelé par les notebooks.
- **`reports/`** *(dossier ajouté au modèle)* : les résultats produits par les notebooks (figures, tableaux de validation croisée et de test, hyperparamètres retenus). Les chiffres et graphiques des slides en proviennent.
- **`data/`** : les données brutes (téléchargées automatiquement) et nettoyées.
- **`docs/`** : les slides de la soutenance.

Ordre d'exécution : `01` → `02` → `03` (le 02 enregistre les hyperparamètres utilisés par le 03 et par `selected_approach/`). Le notebook `selected_approach/modele_final.ipynb` peut ensuite être relancé seul (environ 15 secondes).

---

# 9. Installation

Python 3.9 ou plus récent.

```bash
pip install -r requirements.txt
```

Sur macOS, XGBoost nécessite en plus la bibliothèque OpenMP :

```bash
brew install libomp
```

Puis exécuter les notebooks dans l'ordre (`notebooks/01_…`, `02_…`, `03_…`), et éventuellement `selected_approach/modele_final.ipynb`. Les données sont téléchargées automatiquement depuis l'UCI au premier lancement. Le notebook 02 prend environ 10 minutes (optimisation des hyperparamètres) ; les deux autres moins d'une minute.

---

# 10. Références

- Yeh, I. C. & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
- Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16.
- Comité de Bâle sur le contrôle bancaire, approche notations internes (IRB) fondation : LGD de 45 % pour les créances non garanties.
- Règlement (UE) 2024/1689 (AI Act), annexe III ; Règlement (UE) 2016/679 (RGPD), art. 22.
- Outils d'IA : des assistants d'IA ont été utilisés comme aide à la conception et au code, conformément aux consignes du cours ; chaque choix a été vérifié et compris par le groupe.
