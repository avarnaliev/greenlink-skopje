"""The safe XML parser of the workbook readers (package B1b, 15.11.2026): expat, streamed, without entities."""

import io
import time
from pathlib import Path

import pytest

from genai_skopje.readers import ReadError
from genai_skopje.readers.xmlsafe import END, START, TEXT, namespace_prefix, xml_events
from readerfixtures import DEFAULTS, settings

BILLION_LAUGHS = (b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
                  + b"".join(b'<!ENTITY lol%d "%s">' % (n, (b"&lol%d;" % (n - 1) if n > 1 else b"&lol;") * 10)
                             for n in range(1, 10))
                  + b"]><lolz>&lol9;</lolz>")


def events(data: bytes, chosen=DEFAULTS) -> list[tuple]:
    return list(xml_events(io.BytesIO(data), "book.xlsx: part.xml", chosen))


def test_elements_attributes_and_text_come_in_order_with_their_prefixes() -> None:
    data = b'<x:a xmlns:x="urn:u" x:k="v">one &amp; two<x:b/>three</x:a>'

    assert events(data) == [(START, "x:a", {"xmlns:x": "urn:u", "x:k": "v"}), (TEXT, "one & two"),
                            (START, "x:b", {}), (END, "x:b"), (TEXT, "three"), (END, "x:a")]


def test_a_doctype_without_entities_is_read() -> None:
    assert events(b"<!DOCTYPE a><a/>") == [(START, "a", {}), (END, "a")]


@pytest.mark.parametrize("data", [
    BILLION_LAUGHS,
    b'<!DOCTYPE a [<!ENTITY e "x">]><a/>',
    b'<!DOCTYPE a [<!ENTITY % p "x">]><a/>',
], ids=["billion-laughs", "internal-entity", "parameter-entity"])
def test_a_document_that_declares_an_entity_is_unsupported_and_fast(data: bytes) -> None:
    start = time.perf_counter()
    with pytest.raises(ReadError, match="book.xlsx: part.xml has an entity") as error:
        events(data)

    assert error.value.kind == "unsupported"
    assert time.perf_counter() - start < 1


def test_an_external_entity_is_never_read(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("ZZ-SECRET", encoding="utf-8")
    data = f'<!DOCTYPE a [<!ENTITY e SYSTEM "{secret.as_uri()}">]><a>&e;</a>'.encode()

    with pytest.raises(ReadError, match="has an entity") as error:
        events(data)

    assert error.value.kind == "unsupported" and "ZZ-SECRET" not in str(error.value)


def test_an_external_dtd_is_not_fetched_and_its_entities_are_not_left_out(tmp_path: Path) -> None:
    dtd = tmp_path / "d.dtd"
    dtd.write_text('<!ENTITY e "ZZ-SECRET">', encoding="utf-8")
    data = f'<!DOCTYPE a SYSTEM "{dtd.as_uri()}"><a>x&e;y</a>'.encode()

    # Not fetched, so the entity is unknown; leaving it out would change the text, so it is unsupported.
    with pytest.raises(ReadError, match="has an entity") as error:
        events(data)
    assert error.value.kind == "unsupported" and "ZZ-SECRET" not in str(error.value)


def test_predefined_entities_and_character_references_are_read() -> None:
    assert events(b"<a>&lt;&gt;&quot;&apos;&amp;&#1064;&#x429;</a>") == [(START, "a", {}), (TEXT, "<>\"'&ШЩ"),
                                                                          (END, "a")]


@pytest.mark.parametrize("attributes, prefix", [
    ({"xmlns": "urn:u"}, ""), ({"xmlns:x": "urn:u", "xmlns": "urn:v"}, "x:"), ({"xmlns:x": "urn:v"}, None),
], ids=["default", "prefixed", "not-declared"])
def test_the_prefix_of_a_namespace_is_found_by_its_declaration(attributes: dict, prefix: str | None) -> None:
    assert namespace_prefix(attributes, "urn:u") == prefix


def nested(levels: int) -> bytes:
    return b"<e>" * levels + b"</e>" * levels


def test_nesting_up_to_the_limit_is_read_and_one_more_is_damaged() -> None:
    chosen = settings(max_markup_depth=3)

    assert len(events(nested(3), chosen)) == 6
    with pytest.raises(ReadError, match="book.xlsx: part.xml is nested deeper than 3 levels") as error:
        events(nested(4), chosen)
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("data, where", [(b"<a>ZZ-SECRET</b>", "line 1, column 14"),
                                         (b"<a>\nZZ-SECRET <", "line 2, column 10"), (b"", "line 1, column 0")],
                         ids=["mismatched-tag", "cut", "empty"])
def test_bad_xml_is_damaged_with_its_position_and_no_content(data: bytes, where: str) -> None:
    with pytest.raises(ReadError, match=f"book.xlsx: part.xml is not well-formed XML \\(.*, {where}\\)") as error:
        events(data)

    assert error.value.kind == "damaged" and "ZZ-SECRET" not in str(error.value)


class Counting(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.given = 0

    def read(self, size: int | None = -1) -> bytes:
        block = super().read(size)
        self.given += len(block)
        return block


def test_the_document_is_read_as_a_stream() -> None:
    data = b"<a>" + b"<b>x</b>" * 1_000_000 + b"</a>"
    stream = Counting(data)

    first = next(xml_events(stream, "big.xml", settings(sniff_bytes=4096)))

    assert first == (START, "a", {})
    assert stream.given <= 4096
