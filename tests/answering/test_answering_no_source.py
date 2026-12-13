"""The path without a readable source (package D2 plan, step 1.6, 16.11.2026): no source of the question can be read
outside its guides."""

from pathlib import Path

import pytest

from answerfixtures import FILES, folder, packed_for, question, run_settings
from genai_skopje.answering.loop import no_readable_source
from packing.packingfixtures import store

# A PDF is not read yet: a source with a problem.
FILES_WITH_PDF = FILES | {"SRC_p": ("plan.pdf", b"%PDF-1.4 invented\n")}


@pytest.mark.parametrize("source_ids, none", [
    (("SRC_p",), True),
    (("SRC_p", "SRC_g"), True),
    (("SRC_g",), True),
    (("SRC_p", "SRC_g", "SRC_t"), False),
    (("SRC_w",), False),
])
def test_no_readable_source_outside_the_guides(tmp_path: Path, source_ids: tuple[str, ...], none: bool) -> None:
    data, sources = folder(tmp_path, FILES_WITH_PDF)
    settings = run_settings()

    with store(data) as opened:
        packed, found = packed_for(question(source_ids), data, sources, opened, settings)

    assert any(alias.problem for alias in packed.aliases) == ("SRC_p" in source_ids)
    assert no_readable_source(packed, found) is none
