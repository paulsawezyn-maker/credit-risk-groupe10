"""Pipelines de modélisation : prétraitement + (rééchantillonnage) + modèle.

Le prétraitement est DANS le pipeline : en validation croisée, le scaler et
SMOTE sont ré-appris sur chaque pli d'entraînement uniquement (pas de fuite).
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision",
           "brier": "neg_brier_score"}

MODEL_NAMES = {
    "dummy": "Naïf (classe majoritaire)",
    "logit": "Régression logistique",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "mlp": "Réseau de neurones (MLP)",
}


def preprocessor(num, cat):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
    ])


def make_model(name: str, balance: str = "none", pos_weight: float = 1.0):
    """balance : 'none' | 'weight' (pondération des classes) | 'smote'."""
    w = balance == "weight"
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logit":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if w else None)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                                      class_weight="balanced_subsample" if w else None,
                                      random_state=RANDOM_STATE)
    if name == "xgb":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                             scale_pos_weight=pos_weight if w else 1.0, n_jobs=-1,
                             random_state=RANDOM_STATE)
    if name == "mlp":
        # MLPClassifier n'accepte pas de poids de classes : seul SMOTE est possible
        return MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                             max_iter=300, random_state=RANDOM_STATE)
    raise ValueError(name)


def make_pipeline(name, num, cat, balance="none", pos_weight=1.0):
    steps = [("prep", preprocessor(num, cat))]
    if balance == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", make_model(name, balance, pos_weight)))
    return Pipeline(steps)


def cv_scores(pipe, X, y) -> dict:
    """Moyenne et écart-type des métriques en validation croisée 5 plis."""
    res = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=1)
    out = {}
    for k in SCORING:
        v = res[f"test_{k}"] * (-1 if k == "brier" else 1)
        out[k], out[f"{k}_std"] = v.mean(), v.std()
    return out


# Espaces de recherche des hyperparamètres (recherche aléatoire)
PARAM_SPACES = {
    "logit": {"model__C": loguniform(1e-3, 1e2)},
    "rf": {
        "model__n_estimators": randint(200, 600),
        "model__max_depth": [None, 6, 10, 15],
        "model__min_samples_leaf": randint(5, 80),
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "xgb": {
        "model__n_estimators": randint(150, 700),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 20),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(0.1, 20),
    },
    "mlp": {
        "model__hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32), (64, 32, 16)],
        "model__alpha": loguniform(1e-5, 1e-1),
        "model__learning_rate_init": loguniform(1e-4, 1e-2),
    },
}


def tune(pipe, name, X, y, n_iter=25):
    search = RandomizedSearchCV(pipe, PARAM_SPACES[name], n_iter=n_iter, scoring="roc_auc",
                                cv=CV, n_jobs=-1, random_state=RANDOM_STATE, refit=True,
                                return_train_score=True)
    search.fit(X, y)
    return search


def results_table(rows: dict) -> pd.DataFrame:
    df = pd.DataFrame(rows).T
    cols = ["auc", "auc_std", "f1", "recall", "precision", "brier"]
    return df[[c for c in cols if c in df.columns]].astype(float).round(3)
