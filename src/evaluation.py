"""Évaluation finale : métriques, décision coût-optimale, perte attendue."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from src.config import ROOT
from src.features import feature_list
from src.models import make_pipeline

LGD = 0.45  # perte en cas de défaut : valeur réglementaire Bâle (approche IRB fondation, créances non garanties)


def final_pipelines(with_sex: bool = False) -> dict:
    """Les 4 modèles avec les hyperparamètres retenus au notebook 02."""
    params = json.load(open(ROOT / "reports" / "best_params.json"))
    num, cat = feature_list(engineered=True, with_sex=with_sex)
    pipes = {}
    for m, p in params.items():
        p = {f"model__{k}": (tuple(v) if isinstance(v, list) else v) for k, v in p.items()}
        pipes[m] = make_pipeline(m, num, cat).set_params(**p)
    return pipes, num + cat


def ks_stat(y, p) -> float:
    """Statistique de Kolmogorov-Smirnov : écart maximal entre les distributions de
    scores des bons et des mauvais clients (standard du scoring bancaire)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    auc = roc_auc_score(y, p)
    return {
        "AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "Brier": brier_score_loss(y, p),
        "Rappel": recall_score(y, pred), "Précision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred), "Taux de refus": pred.mean(),
    }


def decision_cost(y, p, threshold: float, cost_ratio: float) -> float:
    """Coût moyen par client, en unités de « marge perdue sur un bon client refusé ».
    Un défaut accepté (faux négatif) coûte `cost_ratio` unités ; un bon client
    refusé (faux positif) coûte 1 unité."""
    pred = p >= threshold
    fn = ((~pred) & (y == 1)).sum()
    fp = (pred & (y == 0)).sum()
    return (cost_ratio * fn + fp) / len(y)


def best_threshold(y, p, cost_ratio: float, grid=None) -> float:
    grid = np.linspace(0.02, 0.9, 177) if grid is None else grid
    costs = [decision_cost(y, p, t, cost_ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


GRADES = ["A", "B", "C", "D", "E"]
GRADE_BOUNDS = [0, 0.10, 0.20, 0.35, 0.60, 1.0]  # bornes de PD de chaque classe de risque


def risk_grades(p) -> pd.Series:
    return pd.cut(p, GRADE_BOUNDS, labels=GRADES, include_lowest=True)


def expected_loss_table(y, p, ead) -> pd.DataFrame:
    """Perte attendue par classe de risque : EL = PD × LGD × EAD,
    comparée à la perte réellement observée (défauts réels × LGD × EAD)."""
    d = pd.DataFrame({"grade": risk_grades(p), "y": y, "pd": p, "ead": ead})
    d["el"] = d["pd"] * LGD * d["ead"]
    d["loss"] = d["y"] * LGD * d["ead"]
    t = d.groupby("grade", observed=False).agg(
        clients=("y", "size"), pd_moyenne=("pd", "mean"), defaut_observe=("y", "mean"),
        exposition=("ead", "sum"), perte_attendue=("el", "sum"), perte_observee=("loss", "sum"))
    t.loc["Total"] = [len(d), d["pd"].mean(), d["y"].mean(), d["ead"].sum(), d["el"].sum(), d["loss"].sum()]
    return t
