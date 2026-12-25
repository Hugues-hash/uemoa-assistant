# The assistant: a language model that may only answer from its tools:
# a search over public BCEAO documents, queries on the EDEN price database, and the demo forecasts.
# Works with any OpenAI-compatible API (OpenAI, or Google Gemini through its OpenAI-compatible endpoint).
import json
import pandas as pd
from openai import OpenAI
from core.retrieval import search
from core.data import inflation_table, PAYS, EDEN_URL, DATA
from core.sql_tool import run_sql, SCHEMA_TEXT

RUBRIQUES = ["Ensemble", "Alimentation", "Transport", "Logement", "Santé", "Enseignement", "Communication",
             "Habillement", "Loisirs", "Ameublement", "Hotels et restaurants", "Boissons alcoolisees, Tabac et stupefiants",
             "Soins personnels et biens divers"]

SYSTEM = """Tu es un assistant de démonstration qui répond aux questions sur les statistiques et les publications publiques de la BCEAO et de l'UEMOA.
Règles strictes :
- Réponds en français (ou en anglais si la question est en anglais), de façon claire et courte.
- Utilise UNIQUEMENT les résultats des outils. N'invente aucun chiffre, aucune date, aucune citation.
- Pour la série d'un pays, appelle obtenir_inflation. Pour un classement, une moyenne ou une comparaison entre plusieurs pays ou rubriques, appelle interroger_base (SQL). Pour une explication, une décision ou une règle, appelle chercher_documents.
- Cite chaque information : [n] pour un passage de document (numéro donné par l'outil), ou [EDEN, code série] pour une donnée.
- Les taux d'inflation calculés à partir des indices EDEN (glissement annuel) peuvent différer légèrement des chiffres officiels publiés dans les communiqués. Si les deux apparaissent, donne les deux et signale l'écart.
- Si les outils ne contiennent pas la réponse, dis-le simplement et propose où chercher. Ne lance pas plus de trois recherches pour une même question.
- Tu n'es pas un service officiel de la BCEAO. Ne donne pas de conseil financier."""

TOOLS = [
    {"type": "function", "function": {
        "name": "chercher_documents",
        "description": "Recherche dans les publications publiques de la BCEAO : communiqués du Comité de Politique Monétaire (2025-2026), Rapports sur la politique monétaire (juin et décembre 2026), rapport sur les prix 2025, rapport sur l'inclusion financière 2024, textes d'application de la loi bancaire, bulletin mensuel des statistiques (sept. 2026).",
        "parameters": {"type": "object", "properties": {"requete": {"type": "string", "description": "mots-clés ou question en français"}}, "required": ["requete"]}}},
    {"type": "function", "function": {
        "name": "obtenir_inflation",
        "description": "Indice des prix à la consommation mensuel (EDEN, BCEAO) et inflation en glissement annuel, de janvier 2000 à octobre 2026.",
        "parameters": {"type": "object", "properties": {
            "pays": {"type": "string", "enum": list(PAYS.values())},
            "debut": {"type": "string", "description": "AAAA-MM, optionnel"},
            "fin": {"type": "string", "description": "AAAA-MM, optionnel"},
            "rubrique": {"type": "string", "enum": RUBRIQUES, "description": "fonction de consommation, 'Ensemble' par défaut"}},
            "required": ["pays"]}}},
    {"type": "function", "function": {
        "name": "interroger_base",
        "description": "Exécute une requête SQL SELECT (SQLite, lecture seule, 200 lignes au plus) sur la base des prix EDEN. " + SCHEMA_TEXT,
        "parameters": {"type": "object", "properties": {"requete_sql": {"type": "string", "description": "une seule requête SELECT"}}, "required": ["requete_sql"]}}},
    {"type": "function", "function": {
        "name": "obtenir_prevision",
        "description": "Prévisions d'inflation (glissement annuel) de novembre 2026 à octobre 2027 produites par le modèle de démonstration de cette application, avec intervalle à 80 % et erreur passée.",
        "parameters": {"type": "object", "properties": {"pays": {"type": "string", "enum": [p for p in PAYS.values() if p != "UMOA (ensemble)"]}}, "required": ["pays"]}}},
]


def run_tool(name, args, sources):
    # executes a tool and records every source shown to the model, so the app can list them under the answer
    if name == "chercher_documents":
        out = []
        for h in search(args["requete"], k=6):
            sources.append({"type": "doc", "title": h["title"], "page": h["page"], "url": h["url"], "text": h["text"]})
            out.append({"n": len(sources), "document": h["title"], "page": h["page"], "extrait": h["text"]})
        return out
    if name == "obtenir_inflation":
        res = inflation_table(args["pays"], args.get("debut"), args.get("fin"), args.get("rubrique", "Ensemble"))
        if res is None:
            return {"erreur": "série introuvable"}
        tab, code = res
        tab = tab.tail(36)  # keep the answer short
        sources.append({"type": "eden", "title": f"EDEN, IPC mensuel, {args['pays']}, {args.get('rubrique', 'Ensemble')}", "code": code, "url": EDEN_URL})
        return {"source": f"EDEN code {code}", "donnees": {d.strftime("%Y-%m"): {"indice": float(r.iloc[0]), "inflation_%": float(r.iloc[1])} for d, r in tab.iterrows()}}
    if name == "interroger_base":
        res = run_sql(args.get("requete_sql", ""))
        if "erreur" not in res:
            sources.append({"type": "sql", "title": "Base des prix EDEN (requête SQL)", "code": args["requete_sql"], "url": EDEN_URL})
        return res
    if name == "obtenir_prevision":
        fc = pd.read_csv(DATA / "previsions.csv")
        fc = fc[(fc.pays == args["pays"]) & (fc.modele == "Combinaison")]
        sources.append({"type": "model", "title": f"Modèle de démonstration (combinaison AR + boosting), {args['pays']}", "url": ""})
        return {"methode": "moyenne d'un modèle AR saisonnier et d'un gradient boosting en panel, testés hors échantillon depuis 2019",
                "previsions": {r.cible[:7]: {"prevision_%": round(r.prevision, 2), "intervalle_80": [round(r.bas_80, 2), round(r.haut_80, 2)]} for r in fc.itertuples()}}
    return {"erreur": "outil inconnu"}


def answer(question, history, api_key, base_url=None, model="gpt-4o-mini", max_steps=6):
    # tool loop: the model asks for tools until it can answer
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    msgs = [{"role": "system", "content": SYSTEM}] + history[-6:] + [{"role": "user", "content": question}]
    sources = []
    for step in range(max_steps):
        # on the last step, no more tools: the model must answer with what it has found
        last = step == max_steps - 1
        r = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS, temperature=0.1,
                                           tool_choice="none" if last else "auto")
        msg = r.choices[0].message
        if not msg.tool_calls:
            return msg.content, sources
        msgs.append({"role": "assistant", "content": msg.content or "", "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, json.loads(tc.function.arguments or "{}"), sources)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, ensure_ascii=False, default=str)})
    return "Je n'ai pas pu terminer la recherche. Reformulez la question, s'il vous plaît.", sources
