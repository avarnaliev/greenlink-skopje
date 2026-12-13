"""Catalogue records and reading-guide sentences of the tree family, on an INVENTED catalogue of a fictitious city
register: the catalogue facts with their fields, glosses and "data as of" lines, and the sentences ranked by general
overlap (shared words, values, numbers, the catalogue of the file a part names)."""

from genai_skopje.geocat.docs import (_gloss, catalogue_facts, doc_sentence_facts, numbers_of, read_catalogue,
                                     shared_words)

NOTES = (
    "Das Verzeichnis der Stadt Beispielburg wird vom Amt Fiktivwesen geführt, siehe unten.\n"
    "\n"
    "![Übersicht](https://example.org/bild.png)\n"
    "\n"
    "**Hinweise zu den Feldern**\n"
    "- Das Feld Kronenmass ist ein Zonoflex-Wert und gilt in 6 Einheiten, siehe Tabelle.\n"
    "- Das QRT-Symbol der Skizze hat einen Pelorix von 5 Einheiten, siehe Tabelle.\n"
    "- Höhenwerte aus Zindermat-Läufen; Kartenstand 2015\n"
    "- Objekte in Blumenfeldern sind selten lückenlos erfasst, siehe [Erläuterung](https://example.org/hilfe).\n"
    "- Ein Mosaik der Gemeinde, Stand 2021\n"
)
RESULT = {
    "title": "Fiktivverzeichnis Beispielburg",
    "name": "fiktiv-verzeichnis",
    "notes": NOTES,
    "dateLastUpdated": "2026-03-01",
    "updateInterval": ["monatlich"],
    "timeRange": "2010-2026",
    "scope": "Stadtgebiet",
    "version": "3",
    "id": "0f8fad5b-d9cb-469f-a165-70867728950e",
    "hash": "0123456789abcdef0123456789abcdef",
    "homepage": "https://example.org/home",
    "longfield": "x" * 81,
    "count": 12,
    "shortnote": "kurz",
    "tags": ["a", {"k": 1}],
    "resources": [{"description": "Ein langer Text zur Ressource, der mehr als zwölf Wörter enthält, "
                                  "damit er als eigener Text gezählt wird und gefunden werden kann."}],
}
OBJ = {"result": RESULT}
GUIDE = (
    "# Reading guide\n"
    "The Zonoflex width of each item is a value taken in the field.\n"
    "Coordinates are given as longitude and latitude.\n"
)


def cat(label="reg", stems=("register", "metadata"), obj=OBJ):
    result = read_catalogue(obj, label, stems)
    assert result is not None
    return result


def test_read_catalogue_valid_and_invalid():
    c = cat()
    assert c.title == "Fiktivverzeichnis Beispielburg" and c.name == "fiktiv-verzeichnis"
    fields = dict(c.fields)
    assert fields["updateInterval"] == "monatlich" and fields["version"] == "3"
    assert fields["scope"] == "Stadtgebiet" and fields["shortnote"] == "kurz"
    assert [k for k, _ in c.fields] == ["dateLastUpdated", "updateInterval", "timeRange", "scope", "version",
                                        "shortnote"]
    for skipped in ("id", "hash", "homepage", "longfield", "count", "tags", "title", "name", "notes"):
        assert skipped not in fields
    pointers = [p for p, _ in c.texts]
    assert "/result/notes" in pointers and "/result/resources/0/description" in pointers
    assert "/result/shortnote" not in pointers
    assert read_catalogue([], "x", ()) is None
    assert read_catalogue({"result": "text"}, "x", ()) is None
    assert read_catalogue({"result": {"name": "n"}}, "x", ()) is None
    assert read_catalogue({"result": {"title": "T"}}, "x", ("a",)) is not None


def test_field_length_boundary():
    at = {"result": {"title": "T", "f80": "y" * 80, "f81": "y" * 81}}
    assert [k for k, _ in cat(obj=at).fields] == ["f80"]


def test_catalogue_facts_fields_and_data_as_of():
    facts = catalogue_facts([cat()], "refresh cycle", 10)
    first = facts[0].sentence
    assert 'Catalogue record "Fiktivverzeichnis Beispielburg" (fiktiv-verzeichnis, file register metadata)' in first
    assert 'dateLastUpdated "2026-03-01"' in first and 'updateInterval "monatlich (monthly)"' in first
    assert 'timeRange "2010-2026"' in first and 'scope "Stadtgebiet"' in first and 'version "3"' in first
    assert all(f.topic == "catalogue" for f in facts)
    assert facts[0].refs[0].file == "reg" and facts[0].refs[0].row is None
    assert facts[0].refs[0].field == "/result/dateLastUpdated"
    stands = {f.value: f for f in facts[1:]}
    assert set(stands) == {"2015", "2021"}
    assert "Höhenwerte aus Zindermat-Läufen" in stands["2015"].sentence
    assert stands["2015"].sentence.startswith("Data as of 2015:")
    assert stands["2015"].refs[0].field == "/result/notes"
    assert len(catalogue_facts([cat()], "", 2)) == 2
    assert catalogue_facts([cat()], "", 0) == []


def test_catalogue_without_fields_has_title_pointer():
    c = cat("x", (), {"result": {"title": "Nur Titel"}})
    fact = catalogue_facts([c], "", 5)[0]
    assert fact.sentence == 'Catalogue record "Nur Titel".' and fact.refs[0].field == "/result/title"


def test_catalogue_facts_order_by_stem_words_and_short_stand_line():
    other = {"result": {"title": "Zweite", "name": "zwei", "dateLastUpdated": "2025-01-01",
                        "notes": "- Zonoflex aus Skizze abgeleitet\n- Kartenstand 2018\nWeitere Worte folgen hier selten."}}
    a, b = cat("reg", ("register",)), cat("inv", ("inventory",), other)
    facts = catalogue_facts([a, b], "the inventory file", 20)
    assert facts[0].refs[0].file == "inv"
    stand = [f for f in facts if f.value == "2018"][0]
    assert "Zonoflex aus Skizze abgeleitet" in stand.sentence and "Kartenstand 2018" in stand.sentence
    assert catalogue_facts([a, b], "register", 1)[0].refs[0].file == "reg"


YEARS_OBJ = {"result": {"title": "Fiktivmodell Beispielburg", "name": "fiktivmodell", "dateLastUpdated": "2026-01-01",
                        "notes": (
    "Rasterdaten:\n"
    "Die Daten stammen aus mehreren Läufen, die wie folgt aufgelistet sind:\n"
    "- Zindermat-Höhen des Kantons (https://example.org/a.b/c); Kartenstand 2015\n"
    "- Mosaik der Stadt [Flug](https://example.org/x); Kartenstand 2018\n"
    "- Raster der Gemeinde &quot;Beispiel&quot;, Stand 2021\n"
    "Weitere Hinweise zum Raster folgen unten im Text der Beschreibung.\n")}}


def test_time_words_put_data_as_of_facts_first():
    c = cat("kr", ("rasters",), YEARS_OBJ)
    for part in ("Which years should I cite?", "On what dates was it built?", "When was it made?",
                 "Which state applies as of now?"):
        facts = catalogue_facts([c, cat()], part, 10)
        assert [f.value for f in facts[:3]] == ["2015", "2018", "2021"], part
    facts = catalogue_facts([c, cat()], "Which years should I cite?", 10)
    assert "Zindermat-Höhen des Kantons" in facts[0].sentence and "https" not in facts[0].sentence
    assert 'Gemeinde "Beispiel"' in facts[2].sentence
    assert facts[3].sentence.startswith("Data as of")
    assert facts[-1].sentence.startswith("Catalogue record")
    for part in ("the refresh cycle of the file", "an older newer input source", "Who looks after the file?"):
        assert catalogue_facts([c], part, 10)[0].sentence.startswith("Catalogue record"), part


def test_data_as_of_marker_is_general():
    notes = (
        "- Raster aus Messflügen, as of 2019\n"
        "- Ein Satz mit status 3.2020 und mehr Text dazu\n"
        "- Ein Satz mit Kartenstand vom 01.02.2018 im Text\n"
        "- Ein Satz mit valid from 2017 im Text drin\n"
        "- Etat du 2016 pour le test des mots\n"
        "- Ein Satz mit der Zahl 2014 ohne Marker im Text\n"
        "- Ein Satz mit Ortsangabe 2013 ohne Datum im Text\n")
    c = cat("x", (), {"result": {"title": "T", "notes": notes}})
    stands = [f.value for f in catalogue_facts([c], "years", 20) if f.sentence.startswith("Data as of")]
    assert stands == ["2019", "3.2020", "01.02.2018", "2017", "2016"]


def test_gloss_is_word_level_with_umlaut_spellings():
    assert _gloss("täglich") == "täglich (daily)"
    assert _gloss("taeglich") == "taeglich (daily)"
    assert _gloss("wöchentlich, woechentlich") == "wöchentlich (weekly), woechentlich (weekly)"
    assert _gloss("hebdomadaire") == "hebdomadaire (weekly)"
    assert _gloss("jaehrlich, unregelmaessig") == "jaehrlich (yearly), unregelmaessig (irregular)"
    assert _gloss("fiktivwort") == "fiktivwort"


def test_shared_words_rules():
    assert shared_words("Der GNSS-Empfänger, WGS84 und Lidar") == {"gnss", "wgs84", "empfanger", "lidar"}
    assert shared_words("Überlauf Schlüssel") == {"uberlauf", "schlussel"}
    assert shared_words("the and 12 ab 2026") == set()
    assert shared_words("Boundaries") == {"boundary"}
    assert shared_words("classes boxes glass trees") == {"class", "box", "glass", "tree"}
    assert shared_words("Kro zon") == set()


def test_numbers_of_digits_and_number_words():
    assert numbers_of("twenty items, five of 3,5 m and 10cm; twelve") == {"20", "5", "3.5", "10", "12"}
    assert numbers_of("twentyone") == set()


def test_cognate_overlap_for_catalogue_sentences():
    c = cat("x", (), {"result": {"title": "T", "notes": (
        "Die Pelorix wird regelmässig geprüft und im Text kurz beschrieben, siehe Anhang.\n"
        "Ein anderer Satz ohne gemeinsames Wort steht hier im Text, siehe Anhang.\n")}})
    facts = doc_sentence_facts("the pelorix", "", [c], [], 5)
    assert len(facts) == 1 and facts[0].value.startswith("Die Pelorix")
    assert facts[0].sentence.startswith("Catalogue text of the x file (German): ")
    assert facts[0].topic == "doc" and facts[0].refs[0].field == "/result/notes"


def test_all_capital_and_digit_tokens_count():
    c = cat("x", (), {"result": {"title": "T", "notes": (
        "Der QRT und der XR7 stehen im Text der Beschreibung, siehe Anhang hier unten.\n"
        "Ein anderer Satz ohne gemeinsames Wort steht hier im Text, siehe Anhang.\n")}})
    facts = doc_sentence_facts("the qrt xr7 value", "", [c], [], 5)
    assert len(facts) == 1 and "QRT" in facts[0].value
    assert len(doc_sentence_facts("an XR7", "", [c], [], 5)) == 1


def test_plural_base_forms_match():
    guide = "The boundaries of a zone are stored in one table.\nColours of the legend follow the theme.\n"
    facts = doc_sentence_facts("a boundary", "", [], [("g", guide)], 5)
    assert len(facts) == 1 and facts[0].value.startswith("The boundaries")


THRESHOLD_NOTES = {"result": {"title": "T", "notes": (
    "Die Zonoflex und Pelorix hier sind in der Karte vermerkt, siehe Tabelle unten.\n"
    "Die Zonoflex sind hier gezeichnet worden und liegen in der Karte vor, siehe Tabelle.\n")}}


def test_threshold_exactly_the_minimum_score():
    c = cat("x", (), THRESHOLD_NOTES)
    # the part shares "zonoflex" with both sentences and "pelorix" with the first only
    facts = doc_sentence_facts("a zonoflex", "", [c], [], 5)
    assert len(facts) == 2
    both = doc_sentence_facts("a zonoflex pelorix", "", [c], [], 5)
    assert [f.value[:20] for f in both] == ["Die Zonoflex und Pel", "Die Zonoflex sind hi"]
    # exactly one point is kept
    only_pelorix = doc_sentence_facts("a pelorix", "", [c], [], 5)
    assert [f.value[:20] for f in only_pelorix] == ["Die Zonoflex und Pel"]
    # question words alone (half a point each, two of them one point) never rescue a sentence the part does not match
    assert doc_sentence_facts("a flux", "a zonoflex pelorix", [c], [], 5) == []


def test_role_bonus_needs_a_match_and_ranks_the_named_file_first():
    other = {"result": {"title": "T2",
                        "notes": "Die Zonoflex im Zweitverzeichnis ist hier beschrieben, siehe den Text unten im Anhang."}}
    a, b = cat("reg", ("register",), THRESHOLD_NOTES), cat("inv", ("inventory",), other)
    facts = doc_sentence_facts("the zonoflex of the inventory", "", [a, b], [], 5)
    assert facts[0].refs[0].file == "inv"
    assert facts[0].sentence.startswith("Catalogue text of the inventory file (German)")
    # the named file without any match gets nothing from the bonus, not even a fallback sentence
    assert doc_sentence_facts("the inventory", "", [a, b], [], 5) == []
    assert doc_sentence_facts("the inventory", "zonoflex pelorix", [a, b], [], 5) == []


def test_question_words_add_half_a_point():
    guide = "The pelorix item shows a zonoflex value.\nThe pelorix item is listed here in the guide.\n"
    facts = doc_sentence_facts("the pelorix", "which zonoflex goes with the pelorix", [], [("g", guide)], 5)
    assert facts[0].value.startswith("The pelorix item shows a zonoflex")


def test_guide_line_number_markdown_clean_and_numbers():
    facts = doc_sentence_facts("zonoflex width", "", [], [("guide", GUIDE)], 5)
    assert facts[0].refs[0].file == "guide" and facts[0].refs[0].row == 2 and facts[0].refs[0].field == ""
    assert facts[0].sentence.startswith('Reading guide: "The Zonoflex width')
    obj = {"result": {"title": "T", "notes": (
        "![img](u.png)\n**Kronenmass** ist das ***Pelorix*** gemäss dem [Plan](http://x.test) des Amtes "
        "mit 5 Stufen.")}}
    facts = doc_sentence_facts("pelorix with five levels", "", [cat(obj=obj)], [], 5)
    assert facts and "*" not in facts[0].sentence and "http" not in facts[0].sentence
    assert "Plan des Amtes" in facts[0].sentence and "img" not in facts[0].sentence


def test_number_match_is_a_token_not_part_of_another_number():
    c = cat("x", (), {"result": {"title": "T", "notes": (
        "Die Werte 15 und 25 stehen hier im Text der Beschreibung, siehe unten im Anhang.\n"
        "Die Werte 5 cm und 7 stehen hier im Text der Beschreibung, siehe unten im Anhang.\n")}})
    facts = doc_sentence_facts("5 and seven", "", [c], [], 5)
    assert len(facts) == 1 and "5 cm" in facts[0].value


def test_none_limit_and_duplicates():
    c = cat()
    assert doc_sentence_facts("violet elephants", "", [c], [("g", GUIDE)], 5) == []
    assert doc_sentence_facts("zonoflex width", "", [c], [("g", GUIDE)], 0) == []
    assert doc_sentence_facts("", "", [c], [("g", GUIDE)], 5) == []
    assert len(doc_sentence_facts("zonoflex", "", [c], [("g", GUIDE)], 1)) == 1
    twice = doc_sentence_facts("zonoflex width", "", [], [("g", GUIDE), ("h", GUIDE)], 5)
    assert len({f.value for f in twice}) == len(twice)


def test_headings_dropped_and_entities_unescaped():
    c = cat("kr", ("rasters",), YEARS_OBJ)
    facts = doc_sentence_facts("zindermat", "", [c], [], 10)
    assert facts and all(not f.value.endswith(":") for f in facts)
    obj = {"result": {"title": "T", "notes": (
        "FIELD_NAME:\nEin Pelorix &quot;Kronenmass&quot; wird hier erwähnt und beschrieben, damit der Text lang "
        "genug ist.")}}
    facts = doc_sentence_facts("pelorix", "", [cat("x", (), obj)], [], 5)
    assert len(facts) == 1 and '"Kronenmass"' in facts[0].value


def test_value_words_boost_and_unlock_sentences():
    obj = {"result": {"title": "T", "notes": (
        "Der Teil Zapfenast kommt je Objekt genau einmal vor und wird so benannt.\n"
        "Ein Objekt hat viele Zweige und Blätter im Frühling, siehe Text.\n"
        "Völlig andere Dinge stehen in diesem Satz ohne Bezug.")}}
    c = cat("x", (), obj)
    assert doc_sentence_facts("parts of the thing", "", [c], [], 5) == []
    facts = doc_sentence_facts("parts of the thing", "", [c], [], 5, value_words=["Zapfen", "Ast", "Zapfenast"])
    assert len(facts) == 1 and "Zapfenast" in facts[0].value
    facts = doc_sentence_facts("", "", [c], [], 5, value_words=["Zweige"])
    assert "Zweige" in facts[0].value


def test_value_word_whole_beats_compound_start():
    guide = ("The wide sheet splits into Zweig and Knospe.\n"
             "Zweigmitte of the sheet is wide.\n")
    facts = doc_sentence_facts("sheet wide", "", [], [("g", guide)], 5, value_words=["Zweig"])
    assert [f.value[:9] for f in facts] == ["The wide ", "Zweigmitt"]
