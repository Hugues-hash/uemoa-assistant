# Loading and preparing the public BCEAO price data (EDEN, monthly consumer price index)
import sqlite3
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
DB = DATA / "uemoa.db"    # SQLite database filled by scripts/etl_eden.py (schema in db/schema.sql)
EDEN_URL = "https://edenpub.bceao.int/"

# EDEN country labels -> clean display names
PAYS = {
    "BENIN": "Bénin", "BURKINA FASO": "Burkina Faso", "COTE D'IVOIRE": "Côte d'Ivoire", "GUINEE BISSAU": "Guinée-Bissau",
    "MALI": "Mali", "NIGER": "Niger", "SENEGAL": "Sénégal", "TOGO": "Togo", "ENSEMBLE UMOA": "UMOA (ensemble)",
}


def load_cpi():
    # one row per country, CPI division and month, read from the database view
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("SELECT pays, code, libelle, date, ipc FROM v_ipc", con, parse_dates=["date"])
    return df


def last_load():
    # the latest successful pipeline run, shown in the app
    with sqlite3.connect(DB) as con:
        return pd.read_sql("SELECT * FROM chargements ORDER BY id DESC", con)


def headline_index(df=None):
    # headline CPI ("Ensemble"), one column per country
    df = load_cpi() if df is None else df
    return df[df["libelle"] == "Ensemble"].pivot_table(index="date", columns="pays", values="ipc").sort_index()


def yoy(index):
    # year-on-year inflation in %, the measure used in BCEAO communications
    return (index / index.shift(12) - 1) * 100


def inflation_table(pays, debut=None, fin=None, rubrique="Ensemble"):
    # small table used by the assistant: monthly year-on-year inflation for one country and one CPI division
    df = load_cpi()
    s = df[(df["pays"] == pays) & (df["libelle"] == rubrique)].set_index("date")["ipc"].sort_index()
    if s.empty:
        return None
    out = pd.DataFrame({"indice": s, "inflation_glissement_annuel_%": yoy(s).round(2)})
    if debut:
        out = out[out.index >= pd.Timestamp(debut)]
    if fin:
        out = out[out.index <= pd.Timestamp(fin)]
    code = df[(df["pays"] == pays) & (df["libelle"] == rubrique)]["code"].iloc[0]
    return out, code
