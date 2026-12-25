# Read-only SQL access to the price database, used by the assistant for rankings, averages and comparisons.
# Safety: the file is opened read-only, only one SELECT (or WITH) statement is accepted,
# long queries are stopped and at most 200 rows come back.
import re, sqlite3, time
from core.data import DB

SCHEMA_TEXT = """Vues disponibles (SQLite) :
- v_inflation(pays, code, libelle, date, ipc, inflation_ga) : inflation en glissement annuel en %, mensuelle.
- v_ipc(pays, code, libelle, date, ipc) : indice des prix mensuel.
pays : 'Bénin', 'Burkina Faso', "Côte d'Ivoire", 'Guinée-Bissau', 'Mali', 'Niger', 'Sénégal', 'Togo', 'UMOA (ensemble)'.
libelle : 'Ensemble' (indice global), 'Alimentation', 'Transport', 'Logement', 'Sante', 'Enseignement', 'Communication', 'Habillement', 'Loisirs', 'Ameublement', 'Hotels et restaurants', 'Boissons alcoolisees, Tabac et stupefiants', 'Soins personnels et biens divers'.
date : texte 'AAAA-MM-01', de 2000-01-01 au dernier mois publié."""

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex)\b", re.I)


def run_sql(query, max_rows=200, max_seconds=3):
    q = query.strip().rstrip(";")
    if ";" in q or not re.match(r"^(select|with)\b", q, re.I) or FORBIDDEN.search(q):
        return {"erreur": "seule une requête SELECT unique est autorisée"}
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)   # read-only at the file level
    start = time.time()
    con.set_progress_handler(lambda: int(time.time() - start > max_seconds), 10000)   # stop long queries
    try:
        cur = con.execute(q)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchmany(max_rows + 1)
        return {"colonnes": cols, "lignes": rows[:max_rows], "tronque": len(rows) > max_rows}
    except sqlite3.Error as e:
        return {"erreur": f"SQL : {e}"}
    finally:
        con.close()
