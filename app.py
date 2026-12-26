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

# palette (inspired by bceao.int: earth brown and gold), used by the CSS and the charts below
GOLD, BROWN, TERRA, SAND, TEXT, MUTED = "#F6B738", "#7B5A4F", "#E07A4F", "#D5C5C0", "#F2EBE5", "#A78F84"
# shared look for every chart: dark, readable labels, one clear hover box per month (French number format)
CHART = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=", ",
             font=dict(color=TEXT, size=14), margin=dict(t=30, b=10), legend=dict(orientation="h", y=-0.15),
             hovermode="x unified", hoverlabel=dict(bgcolor="#2A201B", bordercolor=GOLD, font=dict(color=TEXT, size=15)),
             xaxis=dict(gridcolor="#2E241E", hoverformat="%m/%Y", tickfont=dict(size=13), spikecolor="#7B5A4F", spikethickness=1, spikedash="dot"),
             yaxis=dict(gridcolor="#2E241E", zerolinecolor="#4A372E", tickfont=dict(size=13)))
PAYS_UEMOA = ["Bénin", "Burkina Faso", "Côte d'Ivoire", "Guinée-Bissau", "Mali", "Niger", "Sénégal", "Togo"]

st.markdown(f"""<style>
  /* header band: brown gradient with a thin gold line underneath */
  .hero {{background: linear-gradient(120deg, #3A2A22 0%, #5A3E32 55%, #7B5A4F 100%); border-bottom: 3px solid {GOLD};
          border-radius: 12px; padding: 22px 26px 18px; margin-bottom: 14px;}}
  .hero h1 {{color: {TEXT}; font-size: 2.1rem; margin: 0 0 4px; padding: 0;}}
  .hero p {{color: {SAND}; margin: 0 0 12px; font-size: 1rem;}}
  .chip {{display: inline-block; border: 1px solid rgba(246,183,56,.45); color: {GOLD}; border-radius: 999px;
          padding: 2px 10px; margin: 0 6px 6px 0; font-size: .8rem;}}
  .note {{border-left: 3px solid {GOLD}; background: #251C17; color: {SAND}; padding: 8px 12px; border-radius: 6px; font-size: .85rem;}}
  /* tabs: gold underline on the active tab */
  .stTabs [data-baseweb="tab-list"] {{gap: 18px; border-bottom: 1px solid #3A2C25;}}
  .stTabs [aria-selected="true"] {{color: {GOLD} !important;}}
  /* metric cards */
  [data-testid="stMetric"] {{background: #251C17; border: 1px solid #3A2C25; border-radius: 10px; padding: 10px 14px;}}
  [data-testid="stMetricValue"] {{color: {GOLD};}}
  /* example question buttons */
  .stButton button {{border: 1px solid #4A372E; background: #1E1713; color: {TEXT}; text-align: left;}}
  .stButton button:hover {{border-color: {GOLD}; color: {GOLD};}}
  /* multiselect chips: soft dark chips with gold text instead of solid gold blocks */
  [data-testid="stMultiSelect"] [data-tag], [data-baseweb="tag"] {{background-color: #3A2C25 !important; border: 1px solid rgba(246,183,56,.45) !important; color: {GOLD} !important;}}
  [data-testid="stMultiSelect"] [data-tag] span, [data-testid="stMultiSelect"] [data-tag] button {{color: {GOLD} !important;}}
  footer {{visibility: hidden;}}
</style>""", unsafe_allow_html=True)

st.markdown(f"""<div class="hero">
  <h1>Assistant statistique UEMOA</h1>
  <p>Accès aux données par un assistant conversationnel, et prévision de l'inflation dans les huit pays de l'Union.</p>
  {"".join(f'<span class="chip">{p}</span>' for p in PAYS_UEMOA)}
</div>
<div class="note"><b>Démonstration réalisée par un candidat</b> à partir de données publiques de la BCEAO (EDEN et publications sur bceao.int).
Application non officielle, sans lien avec la BCEAO. Les chiffres doivent être vérifiés dans les sources citées.</div>""", unsafe_allow_html=True)
st.write("")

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
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Inflation observée (EDEN)", line=dict(color=SAND, width=2),
                             hovertemplate="Observée : %{y:.2f} %<extra></extra>"))
    # 80 % interval drawn as two lines with the area between them filled; they show no hover label of their own
    fig.add_trace(go.Scatter(x=fp.cible, y=fp.bas_80, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fp.cible, y=fp.haut_80, mode="lines", fill="tonexty", fillcolor="rgba(246,183,56,0.18)", line=dict(width=0),
                             name="Intervalle à 80 %", hoverinfo="skip"))
    # start the forecast line at the last observed month so the two lines join;
    # the interval bounds travel with each point (customdata) so the hover label can show them
    fx = [infl.index[-1]] + list(fp.cible); fy = [infl.iloc[-1]] + list(fp.prevision)
    bounds = [[infl.iloc[-1], infl.iloc[-1]]] + fp[["bas_80", "haut_80"]].values.tolist()
    fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines+markers", name=f"Prévision ({mod})", customdata=bounds,
                             line=dict(color=GOLD, dash="dash", width=2.5), marker=dict(size=5, color=GOLD),
                             hovertemplate="Prévision : %{y:.2f} %<br>Intervalle à 80 % : %{customdata[0]:.2f} à %{customdata[1]:.2f} %<extra></extra>"))
    # shaded band for the Union's inflation target (1 % to 3 %)
    fig.add_hrect(y0=1, y1=3, fillcolor="rgba(123,90,79,0.25)", line_width=0)
    fig.update_layout(**CHART, height=450, yaxis_title="Glissement annuel, %")
    c2.plotly_chart(fig, width="stretch")
    c2.caption(f"Bande brune : zone cible de l'inflation de l'Union (1 % à 3 %). Dernier mois observé : {infl.index[-1]:%m/%Y}.")

    st.subheader("Les modèles battent-ils une prévision naïve ?")
    st.write("Test hors échantillon : à chaque mois depuis janvier 2019, chaque modèle ne voit que les données passées et prévoit 1 à 12 mois à l'avance. "
             "Erreur mesurée en points de pourcentage (racine de l'erreur quadratique moyenne, RMSE). Plus c'est bas, mieux c'est.")
    scope = st.radio("Périmètre", ["Huit pays ensemble", pays], horizontal=True)
    bb = b if scope == "Huit pays ensemble" else b[b.pays == pays]
    rmse = bb.groupby("h").apply(lambda g: pd.Series({m: np.sqrt(((g.reel - g[m]) ** 2).mean()) for m in MODELS}))
    rmse.index.name = "Horizon (mois)"
    st.dataframe(rmse.round(2).style.highlight_min(axis=1, color="#5A4A1C"), width="stretch")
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
    y = y[sorted(y.columns, key=lambda c: c != "Ensemble")]   # headline index first, so it gets the gold line
    colors = [GOLD, TERRA, SAND, "#8FB996", "#7FA7C9", "#C9A0DC", "#E8D58C", "#B5651D", "#6C9A8B", "#D98880", "#AAB7B8", MUTED, BROWN]
    fig2 = go.Figure([go.Scatter(x=y.index, y=y[c], name=c, line=dict(color=colors[i % len(colors)], width=2),
                                 hovertemplate=c + " : %{y:.2f} %<extra></extra>") for i, c in enumerate(y.columns)])
    fig2.update_layout(**CHART, height=380, yaxis_title="Glissement annuel, %")
    st.plotly_chart(fig2, width="stretch")
    st.caption(f"Inflation en glissement annuel calculée à partir de l'IPC mensuel d'EDEN ({EDEN_URL}), tableau prédéfini 20.")
    st.download_button("Télécharger les données (CSV)", y.round(3).to_csv().encode("utf-8"), file_name=f"inflation_{p2}.csv")

    st.subheader("Base de données et pipeline ETL")
    st.write("Les données ne sont pas lues dans un fichier Excel : un pipeline les extrait d'EDEN, les contrôle, puis les charge dans une base SQLite "
             "(pays, séries, observations mensuelles). Il tourne chaque mois sur GitHub Actions et chaque exécution est journalisée.")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent"; edge [color="#A78F84"];
        node [shape=box, style="rounded,filled", fillcolor="#251C17", color="#F6B738", fontcolor="#F2EBE5", fontname="Helvetica", fontsize=11];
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
