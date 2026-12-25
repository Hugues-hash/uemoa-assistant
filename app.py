# Démo : assistant statistique et prévision de l'inflation pour l'UEMOA
# Built by Kokou Hugues Minasseh from public BCEAO data. Not an official BCEAO product.
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.data import load_cpi, headline_index, yoy, last_load, DATA, DB, EDEN_URL
from core.retrieval import search
from core.forecast import dm_test

st.set_page_config(page_title="Assistant statistique UEMOA (démo)", layout="wide")


@st.cache_resource(show_spinner=False)
def warm_up():
    # load the two Transformer models in the background once per server, so the first question is not slow
    import threading
    threading.Thread(target=lambda: search("inflation", k=1), daemon=True).start()
    return True


warm_up()

st.markdown("""<div style="padding:8px 12px;border-radius:6px;background:#eef2f7;color:#333;font-size:0.9rem">
<b>Démonstration réalisée par un candidat</b> à partir de données publiques de la BCEAO (EDEN et publications sur bceao.int).
Application non officielle, sans lien avec la BCEAO. Les chiffres doivent être vérifiés dans les sources citées.</div>""", unsafe_allow_html=True)
st.title("Assistant statistique UEMOA")
st.caption("Accès aux données par un assistant conversationnel, et prévision de l'inflation dans les huit pays de l'Union.")

tab_chat, tab_prev, tab_data, tab_about = st.tabs(["Assistant", "Prévision de l'inflation", "Données", "Méthode"])

MODELS = ["Naïf", "AR saisonnier", "Boosting", "Combinaison"]


@st.cache_data
def cpi():
    return load_cpi()


@st.cache_data
def bt():
    return pd.read_csv(DATA / "backtest.csv", parse_dates=["origine", "cible"])


@st.cache_data
def fc():
    return pd.read_csv(DATA / "previsions.csv", parse_dates=["origine", "cible"])


# ---------------- Assistant ----------------
def best_sentences(text, question, n=3):
    # in search-only mode, show the sentences of a passage that share the most words with the question
    import re
    from core.retrieval import norm
    words = {w for w in re.findall(r"\w{4,}", norm(question))}
    sents = re.split(r"(?<=[.;:])\s+", text)
    scored = sorted(range(len(sents)), key=lambda i: -len(words & set(re.findall(r"\w{4,}", norm(sents[i])))))
    keep = sorted(scored[:n])
    return " ".join(sents[i] for i in keep)[:700]


def secret(name, default=None):
    # read a setting from .streamlit/secrets.toml; works even when the file does not exist
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


with tab_chat:
    key = secret("LLM_API_KEY", "")
    base = secret("LLM_BASE_URL", None)
    model = secret("LLM_MODEL", "gpt-4o-mini")
    limit = int(secret("MAX_QUESTIONS", 15))
    st.write("Posez une question sur l'inflation, la politique monétaire, l'inclusion financière ou la réglementation bancaire. "
             "Chaque réponse cite sa source.")
    examples = ["Quelle était l'inflation au Togo en octobre 2026 ?",
                "Pourquoi le Comité de Politique Monétaire a-t-il maintenu ses taux en décembre 2026 ?",
                "Quel pays de l'UEMOA avait l'inflation la plus élevée en octobre 2026 ?",
                "Que prévoit le modèle pour l'inflation au Burkina Faso en 2027 ?"]
    cols = st.columns(len(examples))
    clicked = None
    for c, e in zip(cols, examples):
        if c.button(e, width="stretch"):
            clicked = e
    st.session_state.setdefault("msgs", [])
    st.session_state.setdefault("count", 0)
    for m in st.session_state.msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Votre question") or clicked
    if q:
        st.session_state.msgs.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            if not key or st.session_state.count >= limit:
                # no language model available: show the best passages instead
                note = "Mode recherche seule (pas de modèle de langage disponible). Passages les plus pertinents :" if not key else \
                       f"Limite de {limit} questions atteinte pour cette session. Passages les plus pertinents :"
                hits = search(q, k=4)
                text = note + "\n\n" + "\n\n".join(f"**{h['title']}, p. {h['page']}** ([PDF]({h['url']}))\n> {best_sentences(h['text'], q)}" for h in hits)
                st.markdown(text)
            else:
                from core.assistant import answer
                with st.spinner("Recherche dans les données et les publications..."):
                    try:
                        text, sources = answer(q, st.session_state.msgs[:-1], key, base, model)
                        st.session_state.count += 1
                    except Exception as e:
                        text, sources = f"Erreur du service de langage : {type(e).__name__}. Réessayez dans un instant.", []
                st.markdown(text)
                if sources:
                    with st.expander("Sources consultées"):
                        for i, s in enumerate(sources, 1):
                            if s["type"] == "doc":
                                st.markdown(f"[{i}] {s['title']}, page {s['page']} ([PDF]({s['url']}))")
                            elif s["type"] == "eden":
                                st.markdown(f"[{i}] {s['title']}, série {s['code']} ([EDEN]({s['url']}))")
                            elif s["type"] == "sql":
                                st.markdown(f"[{i}] {s['title']} :")
                                st.code(s["code"], language="sql")
                            else:
                                st.markdown(f"[{i}] {s['title']}")
        st.session_state.msgs.append({"role": "assistant", "content": text})

# ---------------- Prévision ----------------
with tab_prev:
    b, f = bt(), fc()
    countries = sorted(b.pays.unique())
    c1, c2 = st.columns([1, 3])
    pays = c1.selectbox("Pays", countries, index=countries.index("Togo"))
    mod = c1.radio("Modèle affiché", MODELS, index=3)
    infl = yoy(headline_index(cpi()))[pays].dropna()
    fp = f[(f.pays == pays) & (f.modele == mod)]
    fig = go.Figure()
    hist = infl.loc["2019":]
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Inflation observée (EDEN)", line=dict(color="#1f3b57")))
    fig.add_trace(go.Scatter(x=list(fp.cible) + list(fp.cible[::-1]), y=list(fp.haut_80) + list(fp.bas_80[::-1]),
                             fill="toself", fillcolor="rgba(70,130,180,0.18)", line=dict(width=0), name="Intervalle à 80 %"))
    # start the forecast line at the last observed month so the two lines join
    fx = [infl.index[-1]] + list(fp.cible); fy = [infl.iloc[-1]] + list(fp.prevision)
    fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines", name=f"Prévision ({mod})", line=dict(color="#c0392b", dash="dash")))
    fig.add_hline(y=1, line=dict(color="grey", dash="dot", width=1)); fig.add_hline(y=3, line=dict(color="grey", dash="dot", width=1))
    fig.update_layout(height=430, yaxis_title="Glissement annuel, %", margin=dict(t=30, b=10), legend=dict(orientation="h", y=-0.15))
    c2.plotly_chart(fig, width="stretch")
    c2.caption(f"Lignes pointillées : zone cible de l'inflation de l'Union (1 % à 3 %). Dernier mois observé : {infl.index[-1]:%m/%Y}.")

    st.subheader("Les modèles battent-ils une prévision naïve ?")
    st.write("Test hors échantillon : à chaque mois depuis janvier 2019, chaque modèle ne voit que les données passées et prévoit 1 à 12 mois à l'avance. "
             "Erreur mesurée en points de pourcentage (racine de l'erreur quadratique moyenne, RMSE). Plus c'est bas, mieux c'est.")
    scope = st.radio("Périmètre", ["Huit pays ensemble", pays], horizontal=True)
    bb = b if scope == "Huit pays ensemble" else b[b.pays == pays]
    rmse = bb.groupby("h").apply(lambda g: pd.Series({m: np.sqrt(((g.reel - g[m]) ** 2).mean()) for m in MODELS}))
    rmse.index.name = "Horizon (mois)"
    st.dataframe(rmse.round(2).style.highlight_min(axis=1, color="#d6eadf"), width="stretch")
    rows = []
    for h in [1, 3, 6, 12]:
        g = bb[bb.h == h].sort_values(["pays", "origine"])
        for m in MODELS[1:]:
            stat, p = dm_test((g.reel - g["Naïf"]).values, (g.reel - g[m]).values, h)
            rows.append({"Horizon": h, "Modèle": m, "Statistique DM": round(stat, 2), "p-valeur": round(p, 3),
                         "Conclusion": "meilleur que le naïf" if (p < 0.05 and stat > 0) else ("moins bon" if (p < 0.05 and stat < 0) else "pas de différence nette")})
    st.write("Test de Diebold-Mariano contre la prévision naïve (5 %) :")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.info("Lecture honnête : sur les huit pays ensemble, l'AR saisonnier et la combinaison battent nettement le naïf à tous les horizons testés. "
            "Mais ce n'est pas vrai partout : au Togo et en Côte d'Ivoire, où l'inflation est restée faible et stable, le naïf fait aussi bien ou mieux. "
            "Un modèle de prévision doit être évalué pays par pays avant d'être utilisé.")

# ---------------- Données ----------------
with tab_data:
    d = cpi()
    p2 = st.selectbox("Pays ", sorted(d.pays.unique()), key="p2")
    rub = st.multiselect("Fonctions de consommation", sorted(d.libelle.unique()), default=["Ensemble", "Alimentation", "Transport"])
    sub = d[(d.pays == p2) & (d.libelle.isin(rub))]
    piv = sub.pivot_table(index="date", columns="libelle", values="ipc")
    y = yoy(piv).loc["2018":]
    st.line_chart(y, height=350)
    st.caption(f"Inflation en glissement annuel calculée à partir de l'IPC mensuel d'EDEN ({EDEN_URL}), tableau prédéfini 20.")
    st.download_button("Télécharger les données (CSV)", y.round(3).to_csv().encode("utf-8"), file_name=f"inflation_{p2}.csv")

    st.subheader("Base de données et pipeline ETL")
    st.write("Les données ne sont pas lues dans un fichier Excel : un pipeline les extrait d'EDEN, les contrôle, puis les charge dans une base SQLite "
             "(pays, séries, observations mensuelles). Il tourne chaque mois sur GitHub Actions et chaque exécution est journalisée.")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica", fontsize=11];
        eden [label="EDEN (BCEAO)\ntableau 20"]; t [label="Mise en forme\n+ contrôles qualité"]; db [label="SQLite\npays / series / observations"];
        app [label="Application\net assistant (SQL)"]; log [label="Journal des\nchargements + anomalies"];
        eden -> t -> db -> app; t -> log }""")
    runs = last_load()
    ok = runs[runs.statut.isin(["succes", "rien_de_nouveau"])]
    c1, c2, c3 = st.columns(3)
    c1.metric("Observations en base", f"{len(d):,}".replace(",", " "))
    c2.metric("Séries", d.code.nunique())
    c3.metric("Dernier mois chargé", ok.dernier_mois.iloc[0] if len(ok) else "aucun")
    with st.expander("Journal des chargements"):
        st.dataframe(runs[["id", "debut", "source", "lignes_lues", "lignes_ajoutees", "lignes_revisees", "dernier_mois", "statut", "message"]],
                     width="stretch", hide_index=True)
    with st.expander("Schéma de la base (db/schema.sql)"):
        st.code(open("db/schema.sql", encoding="utf-8").read(), language="sql")

# ---------------- Méthode ----------------
with tab_about:
    # show which search engine is really running on this server (the Transformers fall back to TF-IDF if they cannot load)
    st.caption(f"Moteur de recherche actif sur ce serveur : {search('inflation', k=1)[0]['methode']}.")
    st.markdown(open("METHODE.md", encoding="utf-8").read())
