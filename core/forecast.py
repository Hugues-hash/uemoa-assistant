# Inflation forecasting for the UEMOA countries, from the monthly EDEN consumer price index.
# Target: year-on-year headline inflation, 1 to 12 months ahead.
# Four models, all tested the same way (rolling origin, only past data at each origin):
#   Naïf          inflation stays where it is today
#   AR saisonnier autoregression on monthly price changes with month effects, one model per country
#   Boosting      gradient boosting trained on all eight countries together (panel), one model per horizon
#   Combinaison   average of AR saisonnier and Boosting
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

H = 12  # longest horizon in months


def prepare(df):
    # headline index and food index, one column per country
    head = df[df["libelle"] == "Ensemble"].pivot_table(index="date", columns="pays", values="ipc").sort_index()
    food = df[df["libelle"] == "Alimentation"].pivot_table(index="date", columns="pays", values="ipc").sort_index()
    return head, food


def yoy(ix):
    return (ix / ix.shift(12) - 1) * 100


# ---------- AR saisonnier ----------
def ar_forecast(index_series, h=H, p=3, window=120):
    # monthly log change of the index
    m = np.log(index_series).diff().dropna().iloc[-window:]
    months = m.index.month
    # design matrix: constant, p lags, 11 month dummies
    rows, ys = [], []
    for i in range(p, len(m)):
        lags = m.values[i - p:i][::-1]
        dummies = np.eye(12)[months[i] - 1][1:]
        rows.append(np.r_[1.0, lags, dummies]); ys.append(m.values[i])
    X, y = np.array(rows), np.array(ys)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    # iterate the forecast month by month
    hist = list(m.values[-p:][::-1])  # most recent first
    last = index_series.index[-1]
    path, level = [], index_series.iloc[-1]
    for k in range(1, h + 1):
        month = (last + pd.DateOffset(months=k)).month
        x = np.r_[1.0, hist[:p], np.eye(12)[month - 1][1:]]
        step = float(x @ beta)
        hist = [step] + hist
        level = level * np.exp(step)
        path.append(level)
    dates = [last + pd.DateOffset(months=k) for k in range(1, h + 1)]
    return pd.Series(path, index=dates)


def ar_yoy(index_series, h=H):
    # turn the index path into year-on-year inflation
    path = ar_forecast(index_series, h)
    full = pd.concat([index_series, path])
    return yoy(full).loc[path.index]


# ---------- Boosting (panel) ----------
def features(head, food):
    # one row per (date, country): what is known at that date
    pi, pif = yoy(head), yoy(food)
    m = np.log(head).diff() * 100
    uemoa = pi["UMOA (ensemble)"]
    out = []
    for c in head.columns:
        if c == "UMOA (ensemble)":
            continue
        f = pd.DataFrame({
            "pi": pi[c], "pi_l1": pi[c].shift(1), "pi_l3": pi[c].shift(3), "pi_l6": pi[c].shift(6),
            "d3": pi[c] - pi[c].shift(3), "m0": m[c], "m1": m[c].shift(1), "m2": m[c].shift(2),
            "food": pif[c], "food_d3": pif[c] - pif[c].shift(3), "uemoa": uemoa,
        })
        f["pays"] = c
        out.append(f)
    return pd.concat(out).dropna(subset=["pi", "pi_l6", "food"])


def boost_fit(feat, pi, origin, h):
    # train on all rows whose target date is known at the origin
    rows = feat[feat.index <= origin - pd.DateOffset(months=h)].copy()
    tgt = []
    for d, c in zip(rows.index, rows["pays"]):
        t = d + pd.DateOffset(months=h)
        tgt.append(pi.at[t, c] - pi.at[d, c] if t in pi.index else np.nan)
    rows["y"] = tgt
    rows = rows.dropna(subset=["y"])
    rows["mois_cible"] = (rows.index + pd.DateOffset(months=h)).month
    X = pd.get_dummies(rows.drop(columns=["y"]), columns=["pays"], dtype=float)
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=3, min_samples_leaf=20, random_state=0)
    model.fit(X, rows["y"])
    return model, X.columns


def boost_predict(model, cols, feat, origin, h):
    rows = feat[feat.index == origin].copy()
    rows["mois_cible"] = (origin + pd.DateOffset(months=h)).month
    X = pd.get_dummies(rows, columns=["pays"], dtype=float).reindex(columns=cols, fill_value=0.0)
    return pd.Series(rows["pi"].values + model.predict(X), index=rows["pays"].values)


# ---------- backtest ----------
def backtest(head, food, start="2019-01-01", refit_every=12):
    pi = yoy(head)
    feat = features(head, food)
    last = head.index[-1]
    origins = [d for d in head.index if d >= pd.Timestamp(start) and d + pd.DateOffset(months=1) <= last]
    countries = [c for c in head.columns if c != "UMOA (ensemble)"]
    models, recs = {}, []
    for n, o in enumerate(origins):
        for h in range(1, H + 1):
            t = o + pd.DateOffset(months=h)
            if t > last:
                continue
            # refit the boosting model once a year to keep the run short
            if h not in models or n % refit_every == 0:
                models[h] = boost_fit(feat, pi, o, h)
            bp = boost_predict(*models[h], feat, o, h)
            for c in countries:
                ar = ar_yoy(head[c].loc[:o], h).iloc[-1]
                naive = pi.at[o, c]
                recs.append({"origine": o, "cible": t, "h": h, "pays": c, "reel": pi.at[t, c],
                             "Naïf": naive, "AR saisonnier": ar, "Boosting": bp[c], "Combinaison": (ar + bp[c]) / 2})
    return pd.DataFrame(recs)


def dm_test(e1, e2, h):
    # Diebold-Mariano test on squared errors, with a Newey-West variance (h-1 lags)
    d = e1 ** 2 - e2 ** 2
    n = len(d); dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n
    stat = dbar / np.sqrt(var) if var > 0 else np.nan
    from scipy.stats import norm
    return stat, 2 * (1 - norm.cdf(abs(stat)))


def final_forecast(head, food, bt):
    # forecasts from the last month with data, with 80% intervals from past errors at each horizon
    pi = yoy(head)
    feat = features(head, food)
    o = head.index[-1]
    countries = [c for c in head.columns if c != "UMOA (ensemble)"]
    q = {}
    for h in range(1, H + 1):
        err = bt[bt.h == h]
        for mname in ["Naïf", "AR saisonnier", "Boosting", "Combinaison"]:
            e = err["reel"] - err[mname]
            q[(h, mname)] = (e.quantile(0.1), e.quantile(0.9))
    recs = []
    for h in range(1, H + 1):
        model, cols = boost_fit(feat, pi, o, h)
        bp = boost_predict(model, cols, feat, o, h)
        t = o + pd.DateOffset(months=h)
        for c in countries:
            ar = ar_yoy(head[c], h).iloc[-1]
            vals = {"Naïf": pi.at[o, c], "AR saisonnier": ar, "Boosting": bp[c], "Combinaison": (ar + bp[c]) / 2}
            for mname, v in vals.items():
                lo, hi = q[(h, mname)]
                recs.append({"origine": o, "cible": t, "h": h, "pays": c, "modele": mname,
                             "prevision": v, "bas_80": v + lo, "haut_80": v + hi})
    return pd.DataFrame(recs)
