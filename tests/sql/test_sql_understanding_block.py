"""The "Understanding" block of the SQL turn (package D1, 25.11.2026), in the shape of the level-1 notes: the parts in
the order of the answer with their dependencies, the expected type, and each condition in exact form with the bound
columns and data values; what stays doubtful is said so. No reading, no block. Invented readings."""

from genai_skopje.answering.understanding import EXCLUDE, Compare, Filter, Part, Period, Understanding
from genai_skopje.sql.binding import Binding, Candidate, Reading, render_understanding

HEAD = "Understanding of the question (read by the model, checked by the program; use the exact columns and values):"


def test_the_block_has_the_parts_their_order_dependencies_type_and_bound_values() -> None:
    reading = Understanding((
        Part("COUNT", "permits", "permit", source="permits.csv", table="Permits 2008",
             filters=(Filter("district", "centar"), Filter("issued", period=Period("2008-02-01", "2008-02-29")))),
        Part("COUNT", "permits", "permit"),
        Part("SHARE", "permits", "permit", part="1", whole="2", depends_on=(1, 2)),
    ), "percentage", 2)
    bindings = (Binding(1, 1, (Reading("permits", "district"),), (Candidate("permits", "district", "Centar"),),
                        "bound"),
                Binding(1, 2, (Reading("permits", "issued_iso"),)))

    assert render_understanding(reading, bindings) == "\n".join([
        HEAD,
        '(1) COUNT of permits (permit); source "permits.csv"; table "Permits 2008"',
        "    - permits.district = 'Centar'",
        "    - permits.issued_iso from 2008-02-01 to 2008-02-29 (both included)",
        "(2) COUNT of permits (permit)",
        "(3) SHARE of permits (permit): part 1, whole 2; depends on (1), (2)",
        "Order of the answer: (1), (2), (3)",
        "Answer type: percentage with 2 decimals"])


def test_doubtful_bindings_are_offered_or_said_unknown() -> None:
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(
        Filter("district", "parks"), Filter("district", "Gazi Baba"), Filter("condition", "O'Hara", polarity=EXCLUDE),
        Filter("confirmed date", period=Period("2008-02-01", "2008-02-29"), polarity=EXCLUDE),
        Filter("approval date", period=Period("2008-01-01", "2008-12-31")), Filter("area", "120", comparator=">"),
        Filter("height", "5", comparator=">", polarity=EXCLUDE), Filter("year", "2015..2019", comparator="between"),
    )),), "count")
    bindings = (
        Binding(1, 1, (Reading("trees", "district"),), (Candidate("trees", "district", "Park North"),
                                                         Candidate("trees", "district", "Park South")), "ambiguous"),
        Binding(1, 2, (Reading("trees", "district"),), (), "unknown"),
        Binding(1, 3, (), (Candidate("trees", "condition", "O'Hara"),), "bound"),
        Binding(1, 4, (Reading("cases", "confirmed_date", samples=("2008-02-03", "2008-03-04")),
                       Reading("cases", "report_date", "confirmed", "Yes", ("2008-02-01",)))),
        Binding(1, 5, ()),
        Binding(1, 6, (Reading("trees", "area"),)),
        Binding(1, 7, (Reading("trees", "height", "tall", "Y"),)),
        Binding(1, 8, (Reading("trees", "year"),)),
    )

    assert render_understanding(reading, bindings).splitlines()[1:] == [
        "(1) COUNT of trees (tree)",
        "    - one of: trees.district = 'Park North'; trees.district = 'Park South'",
        "    - trees.district = \"Gazi Baba\" (no such value found in the data)",
        "    - trees.condition != 'O''Hara'",
        "    - one of: cases.confirmed_date (e.g. 2008-02-03, 2008-03-04); cases.confirmed = 'Yes' and "
        "cases.report_date (e.g. 2008-02-01) not from 2008-02-01 to 2008-02-29 (both included)",
        "    - \"approval date\" (no column found) from 2008-01-01 to 2008-12-31 (both included)",
        "    - trees.area > 120",
        "    - trees.tall = 'Y' and trees.height not > 5",
        "    - trees.year between 2015..2019",
        "Order of the answer: (1)",
        "Answer type: count"]


def test_a_change_and_a_comparison_show_their_operands() -> None:
    reading = Understanding((Part("SUM", "area", ""), Part("SUM", "area", "parks"),
                             Part("CHANGE", "area", "parks", old="(1)", new="(2)", depends_on=(1, 2)),
                             Part("COMPARE", "area", "parks", compare=Compare("(3)", ">", "100"), depends_on=(3,))),
                            "yes_no", 0)

    lines = render_understanding(reading, ()).splitlines()

    assert lines[1] == "(1) SUM of area"
    assert lines[3:5] == ["(3) CHANGE of area (parks): old (1), new (2); depends on (1), (2)",
                          "(4) COMPARE of area (parks): (3) > 100; depends on (3)"]
    assert lines[-1] == "Answer type: yes_no with 0 decimals"


def test_one_decimal_is_said_in_the_singular() -> None:
    assert render_understanding(Understanding((Part("AVG", "area", "park"),), "decimal", 1), ()).endswith(
        "Answer type: decimal with 1 decimal")


def test_the_notes_of_a_part_follow_its_conditions() -> None:
    reading = Understanding((Part("SUM", "area", "green area", filters=(Filter("district", "Centar"),),
                                  notes=("the question says: How many",)),), "decimal")

    assert render_understanding(reading, ()).splitlines()[1:4] == [
        "(1) SUM of area (green area)", "    - \"district\" (no column found) = Centar",
        "    note: the question says: How many"]


def test_a_period_with_another_comparator_is_printed_with_it() -> None:
    reading = Understanding((Part("COUNT", "permits", "permit", filters=(
        Filter("issue date", period=Period("2015-01-01", "2015-01-01"), comparator=">="),
        Filter("issue date", period=Period("January 2015", "present"), comparator=">"))),), "count")

    assert render_understanding(reading, ()).splitlines()[2:4] == [
        '    - "issue date" (no column found) >= 2015-01-01',
        '    - "issue date" (no column found) > the period from January 2015 to present']


def test_no_reading_gives_no_block() -> None:
    assert render_understanding(None, ()) == ""
