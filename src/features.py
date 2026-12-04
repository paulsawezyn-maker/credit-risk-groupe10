"""Feature engineering « métier » et découpage train/test.

Toutes les variables créées sont calculées ligne par ligne, à partir des
seules informations du client : aucune statistique n'est apprise sur
l'ensemble des données, donc aucune fuite d'information du test vers le train.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BILL_AMT, DATA_PROCESSED, PAY_AMT, PAY_STATUS, RANDOM_STATE, TARGET

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
RAW_NUMERIC = ["LIMIT_BAL", "AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT

ENGINEERED = [
    "N_MONTHS_LATE",     # nombre de mois en retard sur 6
    "MAX_DELAY",         # retard maximum observé (en mois)
    "N_MONTHS_INACTIVE", # nombre de mois sans consommation (code -2)
    "UTIL_1",            # taux d'utilisation du plafond en septembre
    "UTIL_MEAN",         # taux d'utilisation moyen sur 6 mois
    "UTIL_MAX",          # taux d'utilisation maximum sur 6 mois
    "BILL_TREND",        # évolution du relevé avril -> septembre, rapportée au plafond
    "PAY_RATIO_1",       # part du relevé d'août remboursée en septembre
    "PAY_RATIO_MEAN",    # part moyenne des relevés remboursée
    "N_MONTHS_NO_PAY",   # nombre de mois sans aucun remboursement alors qu'il y avait une dette
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pay = df[PAY_STATUS]
    bills = df[BILL_AMT].to_numpy(dtype=float)
    paid = df[PAY_AMT].to_numpy(dtype=float)
    limit = df["LIMIT_BAL"].to_numpy(dtype=float)[:, None]

    df["N_MONTHS_LATE"] = (pay > 0).sum(axis=1)
    df["MAX_DELAY"] = pay.clip(lower=0).max(axis=1)
    df["N_MONTHS_INACTIVE"] = (pay == -2).sum(axis=1)

    util = bills / limit
    df["UTIL_1"] = util[:, 0]
    df["UTIL_MEAN"] = util.mean(axis=1)
    df["UTIL_MAX"] = util.max(axis=1)
    df["BILL_TREND"] = (bills[:, 0] - bills[:, 5]) / limit[:, 0]

    # Le paiement du mois i rembourse le relevé du mois précédent (i+1).
    prev_bill = bills[:, 1:]          # relevés d'août (2) à avril (6)
    paid_next = paid[:, :-1]          # paiements de septembre (1) à mai (5)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev_bill > 0, paid_next / prev_bill, 1.0)  # rien à payer -> ratio 1
    ratio = np.clip(ratio, 0, 1)      # rembourser plus que dû = 100 %
    df["PAY_RATIO_1"] = ratio[:, 0]
    df["PAY_RATIO_MEAN"] = ratio.mean(axis=1)
    df["N_MONTHS_NO_PAY"] = ((prev_bill > 0) & (paid_next == 0)).sum(axis=1)
    return df


def feature_list(engineered: bool = True, with_sex: bool = True):
    """Renvoie (variables numériques, variables catégorielles)."""
    num = RAW_NUMERIC + (ENGINEERED if engineered else [])
    cat = CATEGORICAL if with_sex else [c for c in CATEGORICAL if c != "SEX"]
    return num, cat


def split(df: pd.DataFrame, test_size: float = 0.2):
    """Découpage 80/20 stratifié sur la cible, figé par RANDOM_STATE.

    Les données sont une coupe transversale (un client = une ligne, même
    période d'observation pour tous) : un découpage aléatoire stratifié est
    donc légitime, contrairement à une série temporelle.
    """
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET],
                                   random_state=RANDOM_STATE)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.Series(test.index, name="test_index").to_csv(DATA_PROCESSED / "test_index.csv", index=False)
    return train, test
