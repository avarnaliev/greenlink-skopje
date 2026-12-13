"""An invented article of four pages for the tests of the articles family: prose with numbers, thresholds and a
negation, and three layout tables; and helpers to build a paper by hand. Nothing here comes from a real document."""

from dataclasses import replace
from pathlib import Path

from test_articles_paper import layout_pdf, line, make_source, prose

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.articles.menu import ArticleMenu
from genai_skopje.articles.paper import Paper, PaperLimits, Row, Sentence, Table, open_paper, parse_cell
from genai_skopje.dataset import Source

CITE = "Halvorsen et al. (2029)"
FRONT = "Halvorsen et al. 2029. Weir passes on the Ardle river: catch logs and fish counts."

PAGES = [
    [*prose(FRONT,
            "Of the 350 logbooks returned, 6.0% listed a pike.",
            "Among the 140 youth logbooks, 15.0% listed a pike.",
            "Gaps were found in 27 (11.0%) of the 300 weirs surveyed.",
            "Each fish pass must be cleared within 12 minutes.",
            "The weir horn should sound for at least 40 seconds.",
            "No weir older than 85 years was drained during the survey period.",
            "The clearing time fell to 8.5 minutes in the first season.",
            "In the second season the clearing time was 10.0 minutes.")],
    [line((40, "Table 1. Species mix by reach (% of fish counted).")),
     line((40, "Reach"), (200, "Roach"), (360, "Grayling")),
     line((40, "Upper Ardle"), (200, "23.4[19.6–27.3]"), (360, "41.0")),
     line((40, "Mill Reach"), (200, "33.0[29.1–37.2]"), (360, "22.5")),
     line((40, "Lowest Moor"), (200, "16.4[12.3–20.8]"), (360, "33.7")),
     line((40, "Values are shares of all fish counted.")),
     *prose("Reaches were compared with the river board records.")],
    [line((40, "Table 2. Mean pass time and pass length by site.")),
     line((40, "Site"), (200, "Pass time (min)"), (360, "Pass length (m)")),
     line((40, "Upper Ardle"), (200, "8.8[7.6–10.2]"), (360, "42")),
     line((40, "Hawk Weir"), (200, "12.6[11.2–14.1]"), (360, "61")),
     line((40, "Lowmoor"), (200, "16.3[15.1–18.4]"), (360, "77"))],
    [line((40, "Table 3. Landings by stage.")),
     line((40, "Stage"), (200, "Spring landings"), (360, "Autumn landings")),
     line((40, "Staithe"), (200, "3.5"), (360, "7.5")),
     line((40, "Cobble Hythe"), (200, "4.5"), (360, "6.5")),
     line((40, "Ashby"), (200, "5.5"), (360, "8.5")),
     *prose("The autumn landings record late spawners at each stage.")],
]


def paper_source(root: Path, name: str = "halvorsen.pdf", pages=None) -> Source:
    return make_source(root, name, layout_pdf(pages or PAGES))


def open_invented(root: Path, pages=None) -> Paper:
    return open_paper(paper_source(root, pages=pages), root, PaperLimits(), None)


def make_paper(sentences=(), tables=(), name="inv.pdf") -> Paper:
    """A paper built by hand: `sentences` are (text, page) pairs."""
    source = Source("SRC_inv", f"sources/{name}", "Test", name, "Pub", "CC BY 4.0", 1, "0" * 64)
    return Paper(source, (), tuple(Sentence(text, page) for text, page in sentences), tuple(tables), "")


def row(label: str, *cells: str) -> Row:
    return Row(label, tuple(parse_cell(cell) for cell in cells))


def table(number, page, columns, rows, caption="") -> Table:
    return Table(number, caption, page, tuple(columns), tuple(rows), "")


def menu_of(paper: Paper, **settings) -> ArticleMenu:
    settings = {"articles_min_words": 1, "articles_passage_join": 0} | settings
    return ArticleMenu(paper, "", replace(load_answering_settings(), **settings), paper.source)
