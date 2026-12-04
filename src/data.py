"""Téléchargement, chargement et nettoyage du dataset UCI
"Default of Credit Card Clients" (Yeh & Lien, 2009).

Usage en ligne de commande :  python -m src.data
"""
import io
import urllib.request
import zipfile

import pandas as pd

from src.config import CLEAN_FILE, DATA_PROCESSED, DATA_RAW, RAW_FILE, RAW_URL, TARGET


def download_raw(force: bool = False) -> None:
    """Télécharge le fichier Excel brut depuis l'UCI s'il n'est pas déjà présent."""
    if RAW_FILE.exists() and not force:
        return
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RAW_URL) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(DATA_RAW)


def load_raw() -> pd.DataFrame:
    """Données brutes, colonnes d'origine (la ligne 0 du fichier Excel est un titre)."""
    download_raw()
    return pd.read_excel(RAW_FILE, header=1)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage minimal et justifié :

    - PAY_0 renommée PAY_1 pour aligner sur BILL_AMT1 / PAY_AMT1 (septembre 2005) ;
    - cible renommée DEFAULT ;
    - EDUCATION : codes 0, 5, 6 non documentés -> regroupés dans 4 (« autres ») ;
    - MARRIAGE : code 0 non documenté -> regroupé dans 3 (« autres ») ;
    - ID supprimé (identifiant sans contenu prédictif).
    """
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    df = df.drop(columns="ID")
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_clean(save: bool = True) -> pd.DataFrame:
    df = clean(load_raw())
    if save:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_FILE, index=False)
    return df


# Libellés lisibles pour les graphiques et les slides
LABELS = {
    "SEX": {1: "Homme", 2: "Femme"},
    "EDUCATION": {1: "Master/Doctorat", 2: "Licence", 3: "Lycée", 4: "Autres"},
    "MARRIAGE": {1: "Marié(e)", 2: "Célibataire", 3: "Autres"},
}

PAY_STATUS_LABELS = {
    -2: "Pas de conso",
    -1: "Payé en totalité",
    0: "Paiement minimum",
    1: "Retard 1 mois",
    2: "Retard 2 mois",
    3: "Retard 3 mois+",
}


if __name__ == "__main__":
    d = load_clean()
    print(d.shape, f"taux de défaut = {d[TARGET].mean():.2%}", f"-> {CLEAN_FILE}")
