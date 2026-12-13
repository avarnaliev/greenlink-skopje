"""Synthetic unit tests written from general geocat rules (invented catalogues, fields and wording only)."""

from genai_skopje.geocat.docs import catalogue_facts, doc_sentence_facts, read_catalogue
from genai_skopje.geocat.menu import facts_of_kind
from geocatfixtures import HITS_COUNT, facts, first, recognized


def test_doc_breaks_equal_score_ties_by_shorter_sentence_then_order() -> None:
    cat = read_catalogue({
        "result": {
            "title": "Wetterstationen Nordtal",
            "name": "nordtal-net",
            "notes": (
                "Das Messnetz im Gebiet Nordtal umfasst manuelle Pegel entlang der Hauptkanäle und Nebenarme.\n"
                "Sensoren im Nordtal liefern Tagesmittel.\n"
                "Pegel im Nordtal melden auch Hochwasser.\n"
            ),
        }
    }, "c_net", ("station", "metadata"))
    assert cat is not None
    found = doc_sentence_facts("How does the Nordtal network operate?", "", [cat], [], 5)
    assert len(found) == 3
    # Shortest tied sentence wins; equal-length ties break by document order; longest sentence comes last.
    assert found[0].value == "Sensoren im Nordtal liefern Tagesmittel."
    assert found[1].value == "Pegel im Nordtal melden auch Hochwasser."
    assert found[2].value.startswith("Das Messnetz im Gebiet Nordtal umfasst")


def test_filtered_missing_value_priority_covers_both_year_and_named_fields(tmp_path) -> None:
    rec = recognized(tmp_path)
    # Missing year column on a value-filtered subset (named["year"] non-empty, named["empty"] empty).
    for part, expected_total, expected_empty in (
        ("Among Sample Road 3 entries in the ledger, which ones have no year?", 18, 2),
        ("In the ledger, report missing years within Example Lane 7.", 12, 1),
    ):
        found = facts(rec, "record_counts", part)
        assert found[0].name == "records without plant_year", part
        assert found[0].value == expected_empty
        assert found[0].keys == (str(expected_empty), str(expected_total))
        assert all(k in found[0].sentence for k in found[0].keys)
    # Missing non-year named field on a value-filtered subset (named["empty"] non-empty).
    non_year = facts(rec, "record_counts",
                     "Check Example Lane 7 in the ledger for missing geom_extra values.")
    assert non_year[0].name == "records without geom_extra"
    assert non_year[0].value == 12 and non_year[0].keys == ("12",)
    # Without an empty/missing cue, the plain filtered count remains first.
    plain = facts(rec, "record_counts", "Tally the Sample Road 3 items in the ledger.")
    assert plain[0].name == "records with street = Sample Road 3" and plain[0].value == 18


def test_record_counts_notes_related_hits_neutrally_only_when_count_differs(tmp_path) -> None:
    def add_alloy(docs):
        for idx, feat in enumerate(docs["Parts_Solid_View.geojson"]["features"]):
            feat["properties"]["alloy"] = "Bronze" if idx < 2 else "Brass"

    rec = recognized(tmp_path / "subset", "Tabulate the Bronze features in the solid view.", mutate=add_alloy)
    found = facts(rec, "record_counts", "Tabulate the Bronze features in the solid view.")
    assert found[0].value == 2
    assert f"(hits document parts count gives numberOfFeatures = {HITS_COUNT})" in found[0].sentence
    assert "full service" not in found[0].sentence
    assert str(HITS_COUNT) in found[0].keys and "2" in found[0].keys and "Bronze" in found[0].keys
    assert len(found[0].refs) == 2 and all(rec.locate(ref) is not None for ref in found[0].refs)

    # When the related hits XML has the same feature count as the collection, omit the note.
    def equal_hits(docs):
        feats = docs["Parts_Solid_View.geojson"]["features"]
        template = dict(feats[-1])
        while len(feats) < HITS_COUNT:
            feats.append({"type": "Feature", "properties": dict(template["properties"]), "geometry": template["geometry"]})
        add_alloy(docs)

    rec_eq = recognized(tmp_path / "equal", "Tabulate the Bronze features in the solid view.", mutate=equal_hits)
    eq_first = first(rec_eq, "record_counts", "Tabulate the Bronze features in the solid view.")
    assert "numberOfFeatures" not in eq_first.sentence and eq_first.keys == ("2", str(HITS_COUNT - 2), "Bronze")

    # When no related hits document exists for the collection, omit the note.
    rec_no_hits = recognized(tmp_path / "nohits", "Tabulate the North entries in the ledger.")
    no_hits_first = first(rec_no_hits, "record_counts", "Tabulate the North entries in the ledger.")
    assert "numberOfFeatures" not in no_hits_first.sentence


def test_doc_resolves_holding_field_name_and_matches_trailing_compounds(tmp_path) -> None:
    def mutate(docs):
        for i, feat in enumerate(docs["Ledger_Points.geojson"]["features"]):
            feat["properties"]["coating"] = "Galvanized" if i % 2 else "Painted"
        docs["Listing_Catalogue.json"]["result"]["notes"] = (
            "Allgemeine Beschreibung der Bauwerksliste für die Region Musterstadt.\n"
            "- Die Schutzbeschichtung (coating) beschreibt den Korrosionsschutz der Oberfläche.\n"
            "- Jeder Eintrag mit coating wird alle fünf Jahre geprüft.\n"
        )

    # Single-part query naming only a data value ("Painted"), never the column name ("coating").
    q1 = "Why are Painted elements separated from the other ledger entries?"
    rec1 = recognized(tmp_path / "single", q1, mutate=mutate,
                      rename={"Listing_Catalogue.json": "Ledger_Metadata.json"})
    found1 = facts_of_kind(rec1.world, q1, "doc", q1, 5)
    assert found1
    assert any("coating" in f.sentence for f in found1[:2])

    # Two-part follow-up with independent wording inheriting the mentioned value.
    whole = "Tabulate the Galvanized rows in the ledger. Where do the notes define that category?"
    p2 = "Where do the notes define that category?"
    rec2 = recognized(tmp_path / "follow", whole, mutate=mutate,
                      rename={"Listing_Catalogue.json": "Ledger_Metadata.json"})
    found2 = facts_of_kind(rec2.world, whole, "doc", p2, 5)
    assert found2
    assert any("coating" in f.sentence for f in found2[:2])

    # Trailing compound match (>= 6 characters) works on standalone catalogues.
    cat = read_catalogue({
        "result": {
            "title": "Bodenprofil Musterkreis",
            "notes": (
                "Die Lagerungsdichte bestimmt die Tragfähigkeit im Baugrund.\n"
                "Allgemeine Angaben zum Verwaltungsbezirk folgen im Anhang.\n"
            ),
        }
    }, "c_soil", ("soil", "metadata"))
    assert cat is not None
    comp = doc_sentence_facts("What governs the soil bearing capacity?", "", [cat], [], 5, value_words=["dichte"])
    assert comp and "Lagerungsdichte" in comp[0].value


def test_catalogue_orders_by_title_skips_contact_emails_and_orders_multi_catalogue_records() -> None:
    c1 = read_catalogue({
        "result": {
            "title": "Flächenregister Beispielburg",
            "name": "reg-cat",
            "dateLastUpdated": "10.05.2026",
            "updateInterval": "monatlich",
            "metadata_created": "2026-01-01T00:00:00",
            "license_id": "cc-zero",
            "maintainer_email": "info@example.org",
            "version": "1.0",
            "emptyList": "[]",
            "notes": "Amtliches Register aller Flächen im Gebiet von Beispielburg.\n",
        }
    }, "c1", ("register", "metadata"))
    c2 = read_catalogue({
        "result": {
            "title": "Volumenmodell (inkl. 3D)",
            "name": "vol-cat",
            "dateLastUpdated": "20.11.2022",
            "updateInterval": "quartalsweise",
            "version": "1.0",
            "notes": (
                "Kombiniertes Volumenmodell aus Register und Fernmessung (FMS3D).\n"
                "- Basisdaten vom Amt; Kartenstand 2019\n"
                "- Bei Rückfragen zum Export schreiben Sie an support@example.org.\n"
                "- Das Bauteil nutzt eine Normform für den Export ohne direkte Vermessung.\n"
            ),
        }
    }, "c2", ("volume", "metadata"))
    assert c1 is not None and c2 is not None
    assert "emptyList" not in dict(c1.fields)
    # Naming two catalogues puts both catalogue records ahead of stands.
    both_cats = catalogue_facts([c1, c2], "Contrast volume and register catalogues.", 5)
    assert {both_cats[0].refs[0].file, both_cats[1].refs[0].file} == {"c1", "c2"}
    c1_fact = next(f for f in both_cats[:2] if f.refs[0].file == "c1")
    c2_fact = next(f for f in both_cats[:2] if f.refs[0].file == "c2")
    assert "license_id" not in c1_fact.sentence and "maintainer_email" not in c1_fact.sentence
    assert len(c1_fact.sentence) <= 350 and len(c2_fact.sentence) <= 350
    assert 'summary "Kombiniertes Volumenmodell' in c2_fact.sentence
    assert 'dataAsOf "2019"' in c2_fact.sentence
    assert c2_fact.keys == ("20.11.2022",)
    assert c1_fact.keys == ("10.05.2026", "monatlich")
    # Naming a single catalogue by title token keeps its stand lines right after its record.
    single_cat = catalogue_facts([c1, c2], "Inspect the 3D shell", 5)
    assert single_cat[0].refs[0].file == "c2" and single_cat[1].sentence.startswith("Data as of 2019:")

    doc_facts = doc_sentence_facts("Can I trust the volume export?", "", [c1, c2], [], 5)
    assert doc_facts
    assert all("support@example.org" not in f.sentence for f in doc_facts)
    assert any("Normform" in f.sentence for f in doc_facts)


def test_compare_two_fields_includes_differing_value_in_fact_and_keys(tmp_path) -> None:
    rec = recognized(tmp_path)
    found = facts(rec, "record_counts", "Compare kind_a and status_b in the ledger.")
    diff_fact = next(f for f in found if f.value == "15; 12")
    assert "3 rows hold 'V' in field kind_a and 'V (A)' in field status_b" in diff_fact.sentence
    assert "V (A)" in diff_fact.keys and "3" in diff_fact.keys
    assert all(k in diff_fact.sentence for k in diff_fact.keys)
