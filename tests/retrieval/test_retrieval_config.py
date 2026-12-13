"""The limits of retrieval: settings.toml of the retrieval package, with [retrieval] of config.local.toml over
them (package V1 plan, 15.11.2026)."""

import ast
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.retrieval import config as retrieval_config
from genai_skopje.retrieval.config import RetrievalSettings, load_retrieval_settings

PACKAGE = Path(retrieval_config.__file__).parent


def write(path: Path, body: str, encoding: str = "utf-8") -> Path:
    path.write_text("[retrieval]\n" + body + "\n", encoding=encoding)
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_retrieval_settings()

    assert (settings.full_index_max_pieces, settings.top_k, settings.bm25_candidates,
            settings.exact_max_candidates) == (50000, 20, 50, 50)
    assert (settings.value_max_chars, settings.value_ngram_max, settings.max_query_terms,
            settings.min_word_chars, settings.file_stem_min_chars) == (200, 3, 32, 2, 5)
    assert (settings.rrf_k, settings.weight_exact, settings.weight_id, settings.weight_bm25,
            settings.weight_file) == (60, 3.0, 2.0, 1.0, 1.0)
    assert (settings.key_min_distinct_share, settings.key_max_decimal_share,
            settings.categorical_max_distinct) == (0.95, 0.5, 50)
    assert settings.guide_name_patterns == ("guide", "readme")
    assert settings.guide_suffixes == (".md", ".txt")
    assert (settings.guide_whole_max_chars, settings.guide_max_sections) == (8000, 5)
    # Off by default: the owner's decision of 15.11.2026.
    assert settings.scan_on_miss is False
    assert (settings.scan_max_seconds, settings.scan_max_hits) == (20.0, 20)
    assert "the" in settings.stop_words and all(w == w.casefold() for w in settings.stop_words)


def test_a_missing_file_or_none_gives_the_defaults(tmp_path: Path) -> None:
    assert load_retrieval_settings(tmp_path / "absent.toml") == load_retrieval_settings(None)


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_retrieval_settings(write(tmp_path / "c.toml", "top_k = 7\nweight_bm25 = 0.5\n"
                                                                  "scan_on_miss = true"))

    assert (settings.top_k, settings.weight_bm25, settings.scan_on_miss) == (7, 0.5, True)
    assert settings.rrf_k == 60


def test_other_tables_of_the_local_file_are_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('[paths]\ndata_dir = "x"\n[readers]\nsniff_bytes = 10\n', encoding="utf-8")

    assert load_retrieval_settings(path) == load_retrieval_settings()


def test_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    assert load_retrieval_settings(write(tmp_path / "c.toml", "top_k = 3", "utf-8-sig")).top_k == 3


@pytest.mark.parametrize("body, message", [
    ("top_kk = 3", "unknown retrieval setting(s) top_kk"),
    ("top_k = true", "top_k must be a whole number"),
    ("top_k = 2.5", "top_k must be a whole number"),
    ("top_k = 0", "top_k must be above 0"),
    ("scan_max_hits = -1", "scan_max_hits must be above 0"),
    ("weight_exact = -0.1", "weight_exact must be 0 or more"),
    ("weight_exact = true", "weight_exact must be a number"),
    ("key_min_distinct_share = 1.01", "key_min_distinct_share must be above 0 and at most 1"),
    ("key_max_decimal_share = 0", "key_max_decimal_share must be above 0 and at most 1"),
    ("scan_on_miss = 1", "scan_on_miss must be true or false"),
    ("scan_max_seconds = 0", "scan_max_seconds must be above 0"),
    ("scan_max_seconds = false", "scan_max_seconds must be a number"),
    ("guide_suffixes = []", "guide_suffixes must be a non-empty list"),
    ("guide_name_patterns = []", "guide_name_patterns must be a non-empty list"),
    ("stop_words = [1]", "stop_words must be a list of words"),
    ("stop_words = 'the'", "stop_words must be a list of words"),
    ("guide_suffixes = ['']", "guide_suffixes must be a non-empty list"),
], ids=lambda value: value.split(" ")[0] if " = " in value else None)
def test_a_wrong_value_is_a_config_error(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_retrieval_settings(write(tmp_path / "c.toml", body))


@pytest.mark.parametrize("body, name, value", [
    ("weight_exact = 0", "weight_exact", 0.0),
    ("weight_file = 0.0", "weight_file", 0.0),
    ("key_min_distinct_share = 1.0", "key_min_distinct_share", 1.0),
    ("key_max_decimal_share = 1", "key_max_decimal_share", 1.0),
    ("stop_words = []", "stop_words", ()),
    ("stop_words = ['The', 'OF']", "stop_words", ("the", "of")),
    ("scan_max_seconds = 1", "scan_max_seconds", 1.0),
])
def test_a_border_value_is_accepted(tmp_path: Path, body: str, name: str, value: object) -> None:
    settings = load_retrieval_settings(write(tmp_path / "c.toml", body))

    assert getattr(settings, name) == value
    assert type(getattr(settings, name)) is type(value)


def test_a_retrieval_table_that_is_not_a_table_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("retrieval = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[retrieval\] must be a table"):
        load_retrieval_settings(path)


def test_every_setting_has_a_default() -> None:
    assert {item.name for item in fields(RetrievalSettings)} == set(vars(load_retrieval_settings()))


def test_the_retrieval_code_imports_only_the_standard_library_and_this_package() -> None:
    # Stdlib only (package V1 plan, 15.11.2026): no dependency to install or to licence.
    outside = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
            outside += [f"{path.name}: {name}" for name in names
                        if name.split(".")[0] not in sys.stdlib_module_names and name.split(".")[0] != "genai_skopje"]

    assert outside == []
