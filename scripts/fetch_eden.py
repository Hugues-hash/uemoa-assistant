# Downloads the monthly consumer price index from EDEN (BCEAO) and saves it as a tidy CSV.
# EDEN has no API; its "predefined table" export answers a plain form POST.
# Table 20 = IPC mensuel. Countries: B Bénin, C Burkina, A Côte d'Ivoire, S Guinée-Bissau, D Mali, H Niger, K Sénégal, T Togo, Z UMOA.
import io, sys
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1] / "data"
MON = {"JAN": 1, "FEV": 2, "MAR": 3, "AVR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}

def fetch(end_month, end_year):
    r = requests.post("https://edenpub.bceao.int/exportTableauPredefiniEnColonne.php", timeout=120, data={
        "idTab": "20", "params": f"M*B;C;A;S;D;H;K;T;Z*1;2000*{end_month};{end_year}*0*l", "export": "xcl"})
    r.raise_for_status()
    return r.content.decode("latin1")  # semicolon text with comma decimals, despite the .xls name

def tidy(txt):
    rows, country, hdr = [], None, None
    for line in txt.splitlines():
        parts = line.split(";")
        if len(parts) == 2 and parts[1] == "":   # a country title line, e.g. "TOGO;"
            country = parts[0].strip(); continue
        if parts[0] == "CODE":                   # header with the months
            hdr = parts; continue
        if hdr and country and len(parts) > 3:
            for h, v in zip(hdr[2:], parts[2:]):
                v = v.strip()
                if v not in ("-", ""):          # "-" means not yet published
                    rows.append((country, parts[0], parts[1].strip(), pd.Timestamp(int(h[3:]), MON[h[:3]], 1), float(v.replace(",", "."))))
    return pd.DataFrame(rows, columns=["pays", "code", "libelle", "date", "ipc"])

if __name__ == "__main__":
    m, y = (int(a) for a in sys.argv[1:3]) if len(sys.argv) == 3 else (10, 2026)
    df = tidy(fetch(m, y))
    df.to_csv(ROOT / "ipc_mensuel_tidy.csv", index=False)
    print(len(df), "rows, last month", df.date.max().date())
