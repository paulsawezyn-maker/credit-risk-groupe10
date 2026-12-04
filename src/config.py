"""Chemins et constantes partagés par tout le projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

RAW_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_FILE = DATA_RAW / "default of credit card clients.xls"
CLEAN_FILE = DATA_PROCESSED / "credit_clean.csv"

TARGET = "DEFAULT"
RANDOM_STATE = 42

# Mois d'observation (2005) : indice 1 = septembre (le plus récent), 6 = avril
MONTHS = {1: "Sep", 2: "Aoû", 3: "Juil", 4: "Juin", 5: "Mai", 6: "Avr"}
PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
