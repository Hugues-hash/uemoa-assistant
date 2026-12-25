# ETL pipeline for the EDEN monthly consumer price index.
#   Extract:   download table 20 from EDEN (the BCEAO statistics portal)
#   Transform: reshape to one row per series and month, then run quality checks
#   Load:      upsert into the SQLite database (new months are added, revised values are updated)
# Every run is written to the "chargements" table. Run by hand or by the monthly GitHub Action.
#   python scripts/etl_eden.py                   download from EDEN up to the current month
#   python scripts/etl_eden.py --csv file.csv    load an already downloaded tidy file instead
import argparse, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.data import DB, PAYS
from scripts.fetch_eden import fetch, tidy

SCHEMA = ROOT / "db" / "schema.sql"


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def check(df):
    # blocking checks: stop the load rather than store bad data
    problems = []
    if df.empty:
        problems.append("no rows")
    if df.duplicated(["code", "date"]).any():
        problems.append("duplicate series and month")
    unknown = set(df["pays"]) - set(PAYS)
    if unknown:
        problems.append(f"unknown country label {unknown}")
    if not df["code"].str[0].groupby(df["pays"]).nunique().eq(1).all():
        problems.append("a country has several EDEN letters")
    head = df[df["libelle"] == "Ensemble"].sort_values(["code", "date"])
    if (head.groupby("code")["ipc"].pct_change().abs() > 0.25).any():
        problems.append("headline index moves above 25 % in one month")
    return problems


def flag(df):
    # non-blocking checks. EDEN writes 0 for some missing values: they are dropped, not stored.
    # Sub-indices can really jump (base changes, school fees), so big moves are kept but flagged for review.
    zeros = df[df["ipc"] <= 0].assign(type="valeur_nulle", detail="0 dans EDEN, traité comme manquant")
    df = df[df["ipc"] > 0].sort_values(["code", "date"])
    move = df.groupby("code")["ipc"].pct_change()
    jumps = df[move.abs() > 0.25].assign(type="saut_mensuel", detail=(move[move.abs() > 0.25] * 100).round(1).astype(str) + " %")
    return df, pd.concat([zeros, jumps])


def load(con, df, run_at):
    cur = con.cursor()
    # countries and series first (reference tables)
    for nom_eden, part in df.groupby("pays"):
        cur.execute("INSERT OR IGNORE INTO pays VALUES (?, ?, ?)", (part["code"].iloc[0][0], nom_eden, PAYS[nom_eden]))
    for (code, pays, rub), _ in df.groupby(["code", "pays", "libelle"]):
        cur.execute("INSERT OR IGNORE INTO series VALUES (?, ?, ?)", (code, code[0], rub))
    # then observations: count what is new and what EDEN has revised
    old = pd.read_sql("SELECT code, date, ipc FROM observations", con)
    m = df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).merge(old, on=["code", "date"], how="left", suffixes=("", "_old"))
    new = m[m["ipc_old"].isna()]
    revised = m[m["ipc_old"].notna() & ((m["ipc"] - m["ipc_old"]).abs() > 1e-9)]
    cur.executemany(
        "INSERT INTO observations VALUES (?, ?, ?, ?) ON CONFLICT(code, date) DO UPDATE SET ipc = excluded.ipc, charge_le = excluded.charge_le",
        [(r.code, r.date, r.ipc, run_at) for r in pd.concat([new, revised]).itertuples()])
    return len(new), len(revised)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="tidy CSV to load instead of downloading from EDEN")
    args = ap.parse_args()
    run_at = now()
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    run = con.execute("INSERT INTO chargements (debut, source, statut) VALUES (?, ?, 'en_cours')",
                      (run_at, args.csv or "EDEN tableau 20")).lastrowid
    con.commit()
    try:
        if args.csv:
            df = pd.read_csv(args.csv, parse_dates=["date"])
        else:
            today = pd.Timestamp.today()
            df = tidy(fetch(today.month, today.year))
        df["libelle"] = df["libelle"].fillna("").str.strip()
        df = df[df["libelle"] != ""]            # EDEN adds a few rows with no label, they are not series
        problems = check(df)
        if problems:
            raise ValueError("; ".join(problems))
        df, flagged = flag(df)
        added, revised = load(con, df, run_at)
        con.executemany("INSERT INTO anomalies VALUES (?, ?, ?, ?, ?, ?)",
                        [(run, r.code, r.date.strftime("%Y-%m-%d"), r.ipc, r.type, r.detail) for r in flagged.itertuples()])
        status = "succes" if (added or revised) else "rien_de_nouveau"
        con.execute("UPDATE chargements SET fin=?, lignes_lues=?, lignes_ajoutees=?, lignes_revisees=?, dernier_mois=?, statut=? WHERE id=?",
                    (now(), len(df), added, revised, df["date"].max().strftime("%Y-%m"), status, run))
        con.commit()
        print(f"{status}: {len(df)} rows kept, {added} added, {revised} revised, {len(flagged)} flagged, last month {df['date'].max():%Y-%m}")
    except Exception as e:
        con.rollback()
        con.execute("UPDATE chargements SET fin=?, statut='echec', message=? WHERE id=?", (now(), str(e)[:500], run))
        con.commit()
        print("echec:", e)
        sys.exit(1)
    finally:
        con.close()


if __name__ == "__main__":
    main()
