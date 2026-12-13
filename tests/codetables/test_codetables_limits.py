"""The limits of the codetables family in the settings, each tested at its exact value and one past it. Invented files."""

from dataclasses import replace

from codetablesfixtures import corpus_of, recognized, sentences

from genai_skopje.codetables.anchors import anchors_for
from genai_skopje.codetables.menu import find_key


def facts(tmp_path, kind, text, files, **answering):
    return recognized(tmp_path, text, files, **answering).facts_for(kind, text, None, 8)


def test_codetables_stem_chars_a_word_of_exactly_that_many_letters_finds_the_definition_and_one_less_does_not(tmp_path):
    files = {"items.csv": b"GADGET_W;NOTE\n1;a\n", "dico.md": b"Gadget_w : weight of the item.\n"}
    part = "Is the weight blank?"
    found = anchors_for(corpus_of(tmp_path, files, codetables_stem_chars=6), part)
    assert [item.name for item in found.doc_columns] == ["GADGET_W"]
    past = anchors_for(corpus_of(tmp_path / "past", files, codetables_stem_chars=7), part)
    assert past.doc_columns == ()


def test_codetables_min_name_chars_a_value_of_exactly_that_many_letters_is_named_and_one_less_is_not(tmp_path):
    files = {"names.csv": b"NAME\nAbcd\nAbc\n"}
    text = "Is Abcd or Abc there?"
    four = anchors_for(corpus_of(tmp_path, files, codetables_min_name_chars=4), text)
    assert [item.name for item in four.entities] == ["Abcd"]
    three = anchors_for(corpus_of(tmp_path / "three", files, codetables_min_name_chars=3), text)
    assert [item.name for item in three.entities] == ["Abcd", "Abc"]


def test_without_a_document_no_column_is_found_by_its_short_codes_and_with_a_matched_list_the_column_is_found(
        tmp_path):
    part = "Count the records of items.csv by type."
    rows = b"GRADE;NOTE\nAB;first note here\nCD;second note here\n"
    assert facts(tmp_path, "counts", part, {"items.csv": rows}, codetables_small_table_rows=0) == []
    listed = {"items.csv": rows, "dico.md": b"Grade : the grade. AB = Low, CD = High.\n"}
    assert sentences(facts(tmp_path / "list", "counts", part, listed, codetables_small_table_rows=0)) == [
        "In items.csv, GRADE over 2 records: AB (Low) 1; CD (High) 1; blank 0; total 2."]
    # One value that is no code of the list is enough to leave the column out.
    other = {"items.csv": b"GRADE;NOTE\nAB;first note here\nZZ;second note here\n", "dico.md": listed["dico.md"]}
    assert facts(tmp_path / "other", "counts", part, other, codetables_small_table_rows=0) == []
    # An unrelated column name never matches a list by value overlap alone.
    unrelated = {"items.csv": b"CODE;NOTE\nAB;first note here\nCD;second note here\n", "dico.md": listed["dico.md"]}
    assert facts(tmp_path / "unrelated", "counts", part, unrelated, codetables_small_table_rows=0) == []


def test_codetables_doc_columns_max_the_definitions_taken_are_at_most_that_many(tmp_path):
    defs = "".join(f"{name}_w : measure of {name}.\n" for name in ("Aa", "Bb", "Cc", "Dd")).encode()
    files = {"items.csv": b"AA_W;BB_W;CC_W;DD_W\n1;2;3;4\n", "dico.md": defs}
    part = "Which measure?"
    three = anchors_for(corpus_of(tmp_path, files, codetables_doc_columns_max=3), part)
    assert [item.name for item in three.doc_columns] == ["AA_W", "BB_W", "CC_W"]
    four = anchors_for(corpus_of(tmp_path / "four", files, codetables_doc_columns_max=4), part)
    assert [item.name for item in four.doc_columns] == ["AA_W", "BB_W", "CC_W", "DD_W"]


def test_codetables_join_max_candidates_a_key_found_by_the_last_candidate_allowed_and_not_one_past(tmp_path):
    rows = "KEY_A;KEY_B;KEY_C\n" + "".join(f"x;{'pq'[number // 2]};{number}\n" for number in range(4))
    corpus = corpus_of(tmp_path, {"left.csv": rows.encode(), "right.csv": rows.encode()}, codetables_small_table_rows=0)
    left, right = corpus.tables
    key, _ = find_key(left, right, replace(corpus.settings, codetables_join_max_candidates=3))
    assert key is not None and key.left == ("KEY_C",)
    key, pairs = find_key(left, right, replace(corpus.settings, codetables_join_max_candidates=2))
    assert key is None and len(pairs) == 3


def test_codetables_entity_max_distinct_a_column_with_exactly_that_many_values_names_them_and_one_more_does_not(tmp_path):
    files = {"names.csv": b"LABEL\nZandor\nQuilt\nMirven\nZandor\nQuilt\nMirven\n"}
    text = "Is Zandor here?"
    three = anchors_for(corpus_of(tmp_path, files, codetables_small_table_rows=0, codetables_entity_max_distinct=3), text)
    assert [item.name for item in three.entities] == ["Zandor"]
    two = anchors_for(corpus_of(tmp_path / "two", files, codetables_small_table_rows=0, codetables_entity_max_distinct=2),
                      text)
    assert two.entities == ()


def test_codetables_top_labels_the_most_common_labels_listed_are_at_most_that_many(tmp_path):
    labels = "LABEL\n" + "".join(f"Name{word}\n" for word in "ABCDEF" for _ in range(1))
    files = {"names.csv": labels.encode()}
    part = "Which labels does LABEL have?"
    six = facts(tmp_path, "counts", part, files, codetables_small_table_rows=0, codetables_top_labels=6)[0].sentence
    assert six.endswith("NameA (1), NameB (1), NameC (1), NameD (1), NameE (1), NameF (1).")
    five = facts(tmp_path / "five", "counts", part, files, codetables_small_table_rows=0,
                 codetables_top_labels=5)[0].sentence
    assert five.endswith("NameD (1), NameE (1).") and "NameF" not in five


def test_codetables_split_max_values_values_listed_are_at_most_that_many_and_the_rest_is_counted(tmp_path):
    codes = ", ".join(f"C{number} = name{number}" for number in range(1, 14))
    dico = f"Code : the codes. {codes}.\n".encode()

    def sentence(count, tmp):
        rows = "CODE\n" + "".join(f"C{number}\n" for number in range(1, count + 1))
        return facts(tmp, "counts", "How many records of CODE are there in codes.csv?",
                     {"codes.csv": rows.encode(), "dico.md": dico}, codetables_small_table_rows=0,
                     codetables_split_max_values=12)[0].sentence
    assert "more values" not in sentence(12, tmp_path)
    assert "C12 (name12) 1; 1 more values on 1 record;" in sentence(13, tmp_path / "past")


def test_a_number_column_with_more_than_the_split_limit_of_values_gives_no_counts(tmp_path):
    rows = "WEIGHT\n" + "".join(f"{number}.5\n" for number in range(13))
    files = {"parts.csv": rows.encode()}
    part = "How many records of WEIGHT are there in parts.csv?"
    assert facts(tmp_path, "counts", part, files, codetables_small_table_rows=0, codetables_split_max_values=13) != []
    assert facts(tmp_path / "past", "counts", part, files, codetables_small_table_rows=0,
                 codetables_split_max_values=12) == []
    # The counts are then not sure for the part either.
    found = recognized(tmp_path / "sure", part, files, codetables_small_table_rows=0, codetables_split_max_values=12)
    assert "counts" not in found.sure_kinds(part)


def test_codetables_definition_chars_a_definition_of_exactly_that_many_characters_is_whole_and_one_more_is_cut(tmp_path):
    part = "What is the meaning of Field_a?"
    whole = {"items.csv": b"A;B\n1;2\n", "dico.md": b"Field_a : aaaa bbbb cccc dddd eeee ffffx\n"}
    exact = facts(tmp_path, "define", part, whole, codetables_definition_chars=30)
    assert sentences(exact) == ["dico.md defines Field_a: aaaa bbbb cccc dddd eeee ffffx"]
    past = {"items.csv": b"A;B\n1;2\n", "dico.md": b"Field_a : aaaa bbbb cccc dddd eeee ffffxy\n"}
    assert sentences(facts(tmp_path / "past", "define", part, past, codetables_definition_chars=30)) == [
        "dico.md defines Field_a: aaaa bbbb cccc dddd eeee"]
