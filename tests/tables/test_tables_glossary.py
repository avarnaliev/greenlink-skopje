from genai_skopje.tables.glossary import build_glossary, legend

README = """Notes
- Alpha : the first measure of the day
beta = the second measure
gamma - sum of the other two
delta: coded state, 1: low, 2: mid, 3: high
Unrelated sentence about alpha in the middle.
"""

META = """{"fields": [
  {"name": "alpha", "description": "first measure", "units": "kg"},
  {"id": "epsilon", "title": "an extra", "codes": {"0": "off", "1": "on"}}
]}"""


def test_text_glossary_forms():
    g = build_glossary([("readme", README)], ["alpha", "beta", "gamma", "zeta"])
    assert g["alpha"] == "readme: the first measure of the day"
    assert g["beta"] == "readme: the second measure"
    assert g["gamma"] == "readme: sum of the other two"
    assert "zeta" not in g


def test_json_glossary_and_join():
    g = build_glossary([("readme", README), ("meta.json", META)], ["alpha", "epsilon"])
    assert g["alpha"] == "readme: the first measure of the day | meta.json: first measure. units: kg"
    assert g["epsilon"] == "meta.json: an extra"


def test_empty_inputs():
    assert build_glossary([], ["alpha"]) == {}
    assert build_glossary([("d", "text")], []) == {}


def test_legend_text_and_json():
    assert legend([("readme", README)], "delta") == [("readme", {"1": "low", "2": "mid", "3": "high"})]
    assert legend([("meta.json", META)], "epsilon") == [("meta.json", {"0": "off", "1": "on"})]


def test_legend_two_documents_differ():
    other = "delta = 1 = small; 2 = large"
    got = legend([("a", README), ("b", other)], "delta")
    assert [n for n, _ in got] == ["a", "b"]
    assert got[0][1]["1"] == "low" and got[1][1]["1"] == "small"


def test_legend_absent():
    assert legend([("readme", README)], "alpha") == []
    assert legend([("readme", README)], "unknown") == []
