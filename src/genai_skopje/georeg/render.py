"""Small shared helpers of the georeg facts: the Fact builder, the places a fact comes from, and the number formats. A
count is an integer; a derived figure is rounded to the decimals of the Context with exactly that many digits; there
are no thousands separators; an id is written exactly as in the data."""

from collections.abc import Sequence
from itertools import zip_longest

from genai_skopje.gtfs.facts import Fact, RowRef  # the one place the family depends on the shape of a fact
from genai_skopje.georeg.entities import Mentions
from genai_skopje.georeg.load import DETAILS, RECORDS, Building, Extract


def fact(name: str, value: object, sentence: str, refs: Sequence[RowRef] = (), topic: str = "overview",
         keys: Sequence[str] = ()) -> Fact:
    """A fact: `value` is the main figure exactly as the sentence writes it (text or integer); `keys` are up to four
    literal substrings of `sentence` carrying the answer values for the value guard."""
    kept = tuple(dict.fromkeys(str(item) for item in keys if item and str(item) in sentence))[:4]
    return Fact(topic, name, value if isinstance(value, (int, str)) else str(value), "", tuple(refs), "", sentence,
                kept)


def at(extract: Extract, building: Building, field: str = "", roles: Sequence[str] = (RECORDS,),
       plots: bool = False) -> tuple[RowRef, ...]:
    """The places of a building in the files of the given roles (the field is a JSON-Pointer suffix such as
    "addresses/0", items counted from 0); with `plots` only the files that hold plots."""
    found = []
    for role in roles:
        for info in extract.files_of(role):
            number = building.places.get(info.key)
            if number and (info.has_plots or not plots):
                found.append(RowRef(info.key, number, field))
    return tuple(found)


def whole(extract: Extract) -> tuple[RowRef, ...]:
    """The records file as a whole: the place of a fact that counts or adds over the extract."""
    info = extract.file(RECORDS)
    return (RowRef(info.key),) if info else ()


def plot_places(extract: Extract, building: Building, field: str = "") -> tuple[RowRef, ...]:
    return at(extract, building, field, (DETAILS, RECORDS), plots=True)


def fixed(value: float, decimals: int) -> str:
    """A number with exactly `decimals` digits, no separators; a rounded minus zero is written without the sign."""
    text = f"{value:.{decimals}f}"
    return text[1:] if text.startswith("-") and not text.strip("-0.") else text


def percent(ratio: float, decimals: int) -> str:
    """A share 0..1 as a percentage with exactly `decimals` digits."""
    return f"{fixed(ratio * 100, decimals)}%"


def listing(items: Sequence[str], limit: int) -> str:
    """The items joined by commas; over `limit`, the first ones and how many more."""
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} and {len(items) - limit} more"


def plural(count: int, one: str, many: str | None = None) -> str:
    if count == 1:
        return f"1 {one}"
    if many is not None:
        return f"{count} {many}"
    if one.endswith(("s", "x", "z", "ch", "sh")):
        return f"{count} {one}es"
    return f"{count} {one}s"


def has(count: int) -> str:
    return "has" if count == 1 else "have"


def truth(value: object) -> str:
    return "true" if value is True else "false" if value is False else str(value)


def by_round(groups: Sequence[Sequence[Fact]]) -> list[Fact]:
    """The first fact of each group, then the second of each, and so on."""
    return [item for row in zip_longest(*groups) for item in row if item is not None]


def chosen_buildings(extract: Extract, q: Mentions, p: Mentions, limit: int) -> list[Building]:
    """The buildings a part is about: its own ids, else the buildings of its address mentions, else the question's."""
    ids = p.buildings or tuple(dict.fromkeys(i for item in p.addresses for i in item.buildings)) or q.buildings
    return [extract.by_id[item] for item in ids if item in extract.by_id][:limit]
