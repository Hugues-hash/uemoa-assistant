# Basic checks: data, search, forecasts, and the assistant's tool loop (with a fake language model)
import json, types
import pandas as pd
from core.data import load_cpi, headline_index, yoy
from core.retrieval import search
from core import assistant


def test_data_covers_all_countries():
    d = load_cpi()
    assert d["pays"].nunique() == 9
    assert headline_index(d).index.max() >= pd.Timestamp("2026-10-01")


def test_togo_october_2026_inflation():
    # 104.6 / 101.3 - 1 in EDEN, about 3.3 %
    v = yoy(headline_index())["Togo"].loc["2026-10-01"]
    assert 3.0 < v < 3.5


def test_search_finds_december_communique():
    hits = search("Comité de Politique Monétaire décembre 2026 taux directeurs", k=5)
    assert any(h["doc"] == "cpm_2026-12-02.pdf" for h in hits)


def test_backtest_files():
    bt = pd.read_csv("data/backtest.csv")
    assert set(bt.h) == set(range(1, 13))
    assert bt["reel"].notna().all()


class FakeClient:
    # first call asks for a tool, second call answers
    def __init__(self, *a, **k):
        self.n = 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.n += 1
        if self.n == 1:
            tc = types.SimpleNamespace(id="1", function=types.SimpleNamespace(name="obtenir_inflation", arguments=json.dumps({"pays": "Togo", "debut": "2026-10"})),
                                       model_dump=lambda: {"id": "1", "type": "function", "function": {"name": "obtenir_inflation", "arguments": "{}"}})
            msg = types.SimpleNamespace(tool_calls=[tc], content="")
        else:
            assert kw["messages"][-1]["role"] == "tool"
            msg = types.SimpleNamespace(tool_calls=None, content="3,3 % [EDEN, TTTSR3017M0BP]")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def test_tool_loop(monkeypatch):
    monkeypatch.setattr(assistant, "OpenAI", FakeClient)
    text, sources = assistant.answer("Inflation au Togo ?", [], "fake-key")
    assert "3,3" in text and sources[0]["type"] == "eden"


def test_sql_tool_is_read_only():
    from core.sql_tool import run_sql
    top = run_sql("SELECT pays FROM v_inflation WHERE libelle='Ensemble' AND date='2026-10-01' ORDER BY inflation_ga DESC LIMIT 1")
    assert top["lignes"][0][0] == "Burkina Faso"
    assert "erreur" in run_sql("DELETE FROM observations")
    assert "erreur" in run_sql("SELECT 1; DROP TABLE pays")


def test_search_without_transformers_still_works():
    hits = search("pénalités de retard établissement de crédit", k=3, use_transformers=False)
    assert hits and hits[0]["methode"] == "tf-idf"
