"""The articles provider: recognition and its refusal codes, the sources it reads, the PDF before the HTML, the flag,
the run hash and the registry, on invented papers."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
from inventedpaper import CITE, PAGES, paper_source
from pdffixtures import text_pdf
from test_articles_paper import layout_pdf, make_source

from genai_skopje.answering.config import (PROVIDER_PREFIXES, AnsweringSettings, load_answering_settings,
                                           load_run_settings)
from genai_skopje.articles import provider as provider_module
from genai_skopje.articles.menu import ArticleMenu
from genai_skopje.articles.paper import PaperError
from genai_skopje.articles.provider import ArticlesProvider
from genai_skopje.budget import settings_hash
from genai_skopje.dataset import Question
from genai_skopje.families.provider import Menu, NotRecognized
from genai_skopje.families.registry import providers

HTML = (b"<html><head><title>Other</title></head><body><main><p>Halvorsen et al. 2029. Weir passes on the Ardle "
        b"river.</p><p>Of the 350 logbooks returned, 6.0% listed a pike.</p></main></body></html>")
# A question with a number that the sentences of the invented papers print: the passage is sure.
SURE = "What did the 6.0% of logbooks show?"


def settings(**changes):
    base = load_run_settings(None)
    return replace(base, answering=replace(base.answering, family_articles=True, **changes))


def question(source_ids, context=f"The study {CITE} is the one to use.", text=SURE):
    return Question("q-1", "case-1", "urban_greenery", text, context, tuple(source_ids))


def sources_of(root: Path, **named):
    """Sources by id from {id: (file name, bytes)}."""
    from dataclasses import replace as swap
    return {source_id: swap(make_source(root, name, data), source_id=source_id)
            for source_id, (name, data) in named.items()}


def pdf_bytes() -> bytes:
    return layout_pdf(PAGES)


def recognize(root, items, ids, ctx=f"The study {CITE} is the one to use.", cache=None, **changes):
    sources = sources_of(root, **items)
    return ArticlesProvider().recognize(question(ids, ctx), sources, root, (), settings(**changes), cache)


def code_of(call) -> str:
    with pytest.raises(NotRecognized) as refused:
        call()
    return refused.value.code


# ------------------------------------------------------------------------------------------------ recognition

def test_a_cited_pdf_among_the_sources_is_recognised(tmp_path):
    found = recognize(tmp_path, {"SRC_a": ("paper.pdf", pdf_bytes()), "SRC_b": ("table.csv", b"a,b\n1,2\n")},
                      ["SRC_b", "SRC_a"])
    assert isinstance(found, ArticleMenu) and isinstance(found, Menu)
    assert found.source.source_id == "SRC_a" and len(found.paper.tables) == 3
    assert "physical pages" in found.notes
    assert [kind.id for kind in found.kinds()] == ["cells", "figures", "passage"]
    first = found.facts_for("cells", "What is the roach value of Upper Ardle?", None, 5)[0]
    assert first.sentence.startswith("Table 1 (column Roach, p. 2): Upper Ardle 23.4")
    assert first.refs[0].file == "SRC_a"
    assert found.locate(first.refs[0]) == (found.source, "page 2")


def test_the_paper_is_cached_under_the_cache_folder(tmp_path):
    cache = tmp_path / "cache"
    recognize(tmp_path, {"SRC_a": ("paper.pdf", pdf_bytes())}, ["SRC_a"], cache=cache)
    assert len(list((cache / "articles").glob("*.json"))) == 1


def test_without_a_citation_the_question_is_not_recognised(tmp_path):
    items = {"SRC_a": ("paper.pdf", pdf_bytes())}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="Report to two decimals.")) == "no_citation"
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="")) == "no_citation"


def test_a_source_that_does_not_cite_the_work_is_no_candidate(tmp_path):
    other = layout_pdf([[[(40, "Marsh and Ford 2012. Another paper entirely.")]]])
    items = {"SRC_a": ("other.pdf", other)}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"])) == "no_cited_paper"
    # the surname and the year must both be there
    items = {"SRC_a": ("paper.pdf", pdf_bytes())}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="Halvorsen et al. (2044)")) == "no_cited_paper"
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="Marsh et al. (2029)")) == "no_cited_paper"


def test_a_place_and_a_year_in_the_context_is_no_citation_for_a_report_that_holds_both(tmp_path):
    report = layout_pdf([[[(40, "Annual report of Zorvia, 2024. Figures of the year 2024 for Zorvia.")],
                          [(40, "Of the 350 logbooks returned, 6.0% listed a pike.")]]])
    items = {"SRC_a": ("report.pdf", report)}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="Data of Zorvia (2024) are used.")) == "no_citation"
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], ctx="Use Zorvia, 2024 and Zorvia 2024.")) == "no_citation"
    # an author citation of the same name and year is taken
    assert recognize(tmp_path, items, ["SRC_a"], ctx="See Zorvia et al. (2024).").source.source_id == "SRC_a"


def test_only_the_sources_of_the_question_are_read(tmp_path, monkeypatch):
    sources = sources_of(tmp_path, SRC_a=("paper.pdf", pdf_bytes()), SRC_b=("other.pdf", pdf_bytes()),
                         SRC_c=("table.csv", b"a,b\n1,2\n"), SRC_d=("notes.txt", b"words"))
    read = []
    real = provider_module.read_front

    def spy(source, data_dir, limits):
        read.append(source.source_id)
        return real(source, data_dir, limits)
    monkeypatch.setattr(provider_module, "read_front", spy)
    found = ArticlesProvider().recognize(question(["SRC_c", "SRC_a", "SRC_a", "SRC_d", "SRC_missing"]), sources,
                                         tmp_path, (), settings())
    # the cited paper SRC_b is in the manifest but not in the question: it is not read; nor are non-articles
    assert read == ["SRC_a"] and found.source.source_id == "SRC_a"
    read.clear()
    assert code_of(lambda: ArticlesProvider().recognize(question(["SRC_c", "SRC_d"]), sources, tmp_path, (),
                                                        settings())) == "no_cited_paper"
    assert read == []


def test_the_pdf_is_taken_before_the_html(tmp_path):
    items = {"SRC_h": ("paper.html", HTML), "SRC_p": ("paper.pdf", pdf_bytes())}
    assert recognize(tmp_path, items, ["SRC_h", "SRC_p"]).source.source_id == "SRC_p"
    only = recognize(tmp_path, items, ["SRC_h"])
    assert only.source.source_id == "SRC_h" and only.paper.pages == () and only.paper.tables == ()
    sentence = only.facts_for("passage", "How many of the 6.0% of logbooks list a pike?", None, 3)[0]
    assert sentence.sentence == "Of the 350 logbooks returned, 6.0% listed a pike."
    assert sentence.refs == () and sentence.keys == ()
    # an upper-case suffix counts
    upper = recognize(tmp_path, {"SRC_u": ("PAPER.HTM", HTML)}, ["SRC_u"])
    assert upper.source.source_id == "SRC_u"


def test_a_corrupt_or_mismatched_file_is_not_recognised(tmp_path):
    bad = {"SRC_a": ("paper.pdf", b"this is not a pdf at all")}
    assert code_of(lambda: recognize(tmp_path, bad, ["SRC_a"])) == "no_cited_paper"
    # a hash that does not match the manifest: the file is skipped, the question goes on
    sources = sources_of(tmp_path, SRC_a=("paper.pdf", pdf_bytes()))
    sources["SRC_a"] = replace(sources["SRC_a"], sha256="0" * 64)
    assert code_of(lambda: ArticlesProvider().recognize(question(["SRC_a"]), sources, tmp_path, (),
                                                        settings())) == "no_cited_paper"
    # a corrupt PDF next to a good HTML: the HTML is the paper
    items = {"SRC_a": ("paper.pdf", b"this is not a pdf at all"), "SRC_h": ("paper.html", HTML)}
    assert recognize(tmp_path, items, ["SRC_a", "SRC_h"]).source.source_id == "SRC_h"
    # a missing file
    gone = sources_of(tmp_path, SRC_a=("paper.pdf", pdf_bytes()))
    (tmp_path / gone["SRC_a"].file).unlink()
    assert code_of(lambda: ArticlesProvider().recognize(question(["SRC_a"]), gone, tmp_path, (),
                                                        settings())) == "no_cited_paper"


def test_a_paper_that_cannot_be_opened_is_unreadable(tmp_path, monkeypatch):
    items = {"SRC_a": ("paper.pdf", pdf_bytes())}

    def broken(*args):
        raise PaperError("unreadable", "no")
    monkeypatch.setattr(provider_module, "open_paper", broken)
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"])) == "unreadable"

    def crash(*args):
        raise RecursionError("deep")
    monkeypatch.setattr(provider_module, "open_paper", crash)
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"])) == "unreadable"


def test_the_limits_come_from_the_settings(tmp_path):
    items = {"SRC_a": ("paper.pdf", pdf_bytes())}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], articles_max_bytes=100)) == "no_cited_paper"
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], articles_max_pages=2)) == "no_cited_paper"
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"], articles_max_text_chars=50)) == "no_cited_paper"
    assert recognize(tmp_path, items, ["SRC_a"], articles_max_pages=4).paper.pages[-1].number == 4


def test_a_front_without_text_is_no_candidate(tmp_path):
    items = {"SRC_a": ("empty.pdf", text_pdf([[]]))}
    assert code_of(lambda: recognize(tmp_path, items, ["SRC_a"])) == "no_cited_paper"


# ------------------------------------------------------------------------------------------------ flag, hash, registry

def test_the_flag_is_off_by_default_and_turns_the_provider_on():
    base = load_run_settings(None).answering
    assert base.family_articles is False
    assert ArticlesProvider().enabled(base) is False
    assert ArticlesProvider().enabled(replace(base, family_articles=True)) is True
    assert ArticlesProvider().name == "articles"


def test_the_provider_is_in_the_registry_before_tables_and_after_the_others():
    names = [provider.name for provider in providers()]
    assert names.index("articles") == names.index("tables") - 1
    assert names.index("articles") > names.index("linked")
    assert names[-1] == "tables"


def test_the_prefix_of_the_family_is_registered():
    assert PROVIDER_PREFIXES["family_articles"] == "articles_"
    assert all(name.startswith("articles_") or name == "family_articles" for name in asdict(
        load_answering_settings()) if "articles" in name)


def test_with_the_flag_off_the_run_hash_does_not_hold_the_articles_settings():
    base = load_run_settings(None)
    prompts = {"a": "b"}
    changed = replace(base, answering=replace(base.answering, articles_cells_chars=5, articles_units=("furlong",),
                                              articles_passage_sentences=1))
    assert changed.run_hash(prompts) == base.run_hash(prompts)
    names = {name for name in asdict(base.answering) if name.startswith("articles_") or name == "family_articles"}
    assert len(names) > 30
    without = {name: value for name, value in asdict(base.answering).items()
               if name not in names and not name.startswith(("sql_audit_notes", "family_", *PROVIDER_PREFIXES.values()))}
    expected = settings_hash({"model": base.model, "answering": without, "packing": base.packing,
                              "retrieval": base.retrieval, "readers": base.readers, "tools": base.tools,
                              "prompts": base.prompt_hashes(prompts), "vision": base.vision})
    assert base.run_hash(prompts) == expected
    # with it on they are in it, and the flag too
    on = replace(base, answering=replace(base.answering, family_articles=True))
    assert on.run_hash(prompts) != base.run_hash(prompts)
    assert replace(on, answering=replace(on.answering, articles_cells_chars=5)).run_hash(prompts) != on.run_hash(prompts)
    # another family on, this one off: its settings are still out of the hash
    other = replace(base, answering=replace(base.answering, family_gtfs=True))
    twin = replace(other, answering=replace(other.answering, articles_cells_chars=5))
    assert twin.run_hash(prompts) == other.run_hash(prompts)


def test_the_defaults_of_the_class_are_the_values_of_settings_toml():
    loaded = load_answering_settings()
    from dataclasses import fields
    for item in fields(AnsweringSettings):
        if item.name.startswith("articles_"):
            assert getattr(loaded, item.name) == item.default, item.name
    assert loaded.articles_cells_chars == 900 and loaded.articles_passage_sentences == 8
    assert {"at least", "no less than"} <= set(loaded.articles_threshold_min_words)
    assert {"at most", "no more than"} <= set(loaded.articles_threshold_max_words)
    assert {"outside", "minus"} <= set(loaded.articles_complement_words)
    assert not set(loaded.articles_order_low_words) & set(loaded.articles_order_high_words)
    assert not {"order", "rank"} & (set(loaded.articles_order_low_words) | set(loaded.articles_order_high_words))
    assert "%" not in loaded.articles_units and "percent" in loaded.articles_percent_words
    assert loaded.articles_stop_words == tuple(dict.fromkeys(loaded.articles_stop_words))


def test_an_articles_setting_is_checked_when_it_is_read(tmp_path):
    from genai_skopje.config import ConfigError
    for line in ("articles_cells_chars = 0", "articles_units = [\"\"]", "articles_stop_words = 3",
                 "family_articles = 1", "articles_wholes_max = true"):
        path = tmp_path / "x.toml"
        path.write_text(f"[answering]\n{line}\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_answering_settings(path)
    path = tmp_path / "ok.toml"
    path.write_text("[answering]\nfamily_articles = true\narticles_units = [\"Furlong\", \"furlong\"]\n",
                    encoding="utf-8")
    loaded = load_answering_settings(path)
    assert loaded.family_articles is True and loaded.articles_units == ("furlong",)


def test_the_files_written_have_unix_line_ends():
    root = Path(__file__).resolve().parents[2]
    for relative in ("src/genai_skopje/answering/config.py", "src/genai_skopje/answering/settings.toml",
                     "src/genai_skopje/articles/menu.py", "src/genai_skopje/articles/cells.py",
                     "src/genai_skopje/articles/quantities.py", "src/genai_skopje/articles/passage.py",
                     "src/genai_skopje/articles/words.py", "src/genai_skopje/articles/provider.py",
                     "src/genai_skopje/families/registry.py", "dev/tools/part_sheets.py"):
        assert b"\r\n" not in (root / relative).read_bytes(), relative


def test_the_paper_source_helper_makes_a_readable_pdf(tmp_path):
    assert paper_source(tmp_path).file.endswith(".pdf")
