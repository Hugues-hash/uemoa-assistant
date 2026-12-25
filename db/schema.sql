-- Data model for the EDEN monthly consumer price index (BCEAO), stored in SQLite.
-- One country has many series (one per consumption function), one series has many monthly observations.

CREATE TABLE IF NOT EXISTS pays (
    code_pays  TEXT PRIMARY KEY,          -- EDEN letter: B Bénin, C Burkina, A Côte d'Ivoire, S Guinée-Bissau, D Mali, H Niger, K Sénégal, T Togo, Z UMOA
    nom_eden   TEXT NOT NULL UNIQUE,      -- label as written in EDEN, e.g. COTE D'IVOIRE
    nom        TEXT NOT NULL              -- display name, e.g. Côte d'Ivoire
);

CREATE TABLE IF NOT EXISTS series (
    code       TEXT PRIMARY KEY,          -- EDEN series code, e.g. TTTSR3017M0BP
    code_pays  TEXT NOT NULL REFERENCES pays(code_pays),
    rubrique   TEXT NOT NULL,             -- consumption function, e.g. Alimentation, or Ensemble for the headline index
    UNIQUE (code_pays, rubrique)
);

CREATE TABLE IF NOT EXISTS observations (
    code       TEXT NOT NULL REFERENCES series(code),
    date       TEXT NOT NULL,             -- first day of the month, YYYY-MM-DD
    ipc        REAL NOT NULL CHECK (ipc > 0),
    charge_le  TEXT NOT NULL,             -- when this value was last loaded or revised
    PRIMARY KEY (code, date)
);

-- one row per pipeline run, so every load can be audited
CREATE TABLE IF NOT EXISTS chargements (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    debut          TEXT NOT NULL,
    fin            TEXT,
    source         TEXT NOT NULL,
    lignes_lues    INTEGER,
    lignes_ajoutees INTEGER,
    lignes_revisees INTEGER,
    dernier_mois   TEXT,
    statut         TEXT NOT NULL,          -- succes, echec, or rien_de_nouveau
    message        TEXT
);

-- values the checks flagged but did not block (kept for review, see scripts/etl_eden.py)
CREATE TABLE IF NOT EXISTS anomalies (
    chargement_id INTEGER NOT NULL REFERENCES chargements(id),
    code       TEXT NOT NULL,
    date       TEXT NOT NULL,
    ipc        REAL,
    type       TEXT NOT NULL,             -- valeur_nulle (0 in EDEN, treated as missing) or saut_mensuel (move above 25 % in one month)
    detail     TEXT
);

-- the view the app reads: one row per country, function and month
CREATE VIEW IF NOT EXISTS v_ipc AS
SELECT p.nom AS pays, s.code, s.rubrique AS libelle, o.date, o.ipc
FROM observations o
JOIN series s ON s.code = o.code
JOIN pays p ON p.code_pays = s.code_pays;

-- year-on-year inflation (in %), the measure used in BCEAO communications: index / index 12 months earlier - 1
CREATE VIEW IF NOT EXISTS v_inflation AS
SELECT a.pays, a.code, a.libelle, a.date, a.ipc, ROUND((a.ipc / b.ipc - 1) * 100, 2) AS inflation_ga
FROM v_ipc a
JOIN v_ipc b ON b.code = a.code AND b.date = date(a.date, '-1 year');
