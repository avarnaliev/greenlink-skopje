"""The `catalogue` kind: what the variable catalogue says. For each variable the part names: its description, role, type,
units (or "not given") and missing values; the fields of the data-set object (the number of instances, of features, the
missing-values flag, ...) that the part asks about, and the counts of variables by role."""

import re

from genai_skopje.designs.entities import Part, cue, stem, stems_of
from genai_skopje.designs.load import FEATURE, TARGET, Design, Field, Variable, pointer_ref
from genai_skopje.designs.render import fact, label, plural
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact

NOT_GIVEN = "not given"


def _field_words(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _shown(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return NOT_GIVEN if value is None else str(value)


def variable_fact(item: Variable) -> Fact:
    units = item.units or NOT_GIVEN
    missing = item.missing or NOT_GIVEN
    kind = item.type or NOT_GIVEN
    lead = f"{item.name} stands for {item.description}" if item.description else item.name
    sentence = (f"{lead}: its role is {item.role}, its type is {kind}, its units are {units} and its missing values are "
                f"{missing}.")
    return fact(f"catalogue variable {item.name}", sentence, [], (item.role, kind, units, missing))


def field_facts(design: Design, part: Part, w: Words) -> list[Fact]:
    """The data-set fields whose name shares a word with the part (not a generic one such as "number" or "set")."""
    wanted = {stem(item) for item in stems_of(part.text)} - {stem(item) for item in w.guide_stop_words}
    wanted -= {stem(item) for item in w.dataset_field_stops}
    out = []
    for item in design.catalogue.fields:
        words = {stem(word) for word in _field_words(item.name)} - {stem(word) for word in w.dataset_field_stops}
        if words & wanted:
            sentence = f"The data-set field {item.name} of the catalogue is {_shown(item.value)}."
            out.append(fact(f"catalogue field {item.name}", sentence, [pointer_ref(design.catalogue.key, item.pointer)],
                            (_shown(item.value),)))
    return out


def role_counts(design: Design) -> Fact:
    items = design.catalogue.variables
    features = sum(item.role == FEATURE for item in items)
    targets = sum(item.role == TARGET for item in items)
    other = len(items) - features - targets
    sentence = (f"The catalogue lists {plural(len(items), 'variable')}: {features} with the role {FEATURE}, {targets} with the "
                f"role {TARGET} and {other} with another role.")
    refs = [pointer_ref(design.catalogue.key, items[0].pointer[:-1])] if items else []
    return fact("catalogue role counts", sentence, refs, (str(len(items)), str(features), str(targets)))


def _shared_field(design: Design, part: Part, w: Words) -> Fact | None:
    """One fact for several named variables when the part asks about one field of them (units, role, type, missing
    values or description): the variables with the same value are said together, `R1 (Yield Rate) and R2 (Purity
    Score): units not given in the catalogue (null)`."""
    names = [name for name in part.m.variables[:w.max_listed_variables] if name in design.catalogue.by_name]
    stems = stems_of(part.text)
    asked = [(label, words, getter) for label, words, getter in (
        ("units", w.field_units_words, lambda item: item.units),
        ("role", w.field_role_words, lambda item: item.role),
        ("type", w.field_type_words, lambda item: item.type),
        ("missing values", w.field_missing_words, lambda item: item.missing),
        ("description", w.field_description_words, lambda item: item.description))
             if cue(part.text, stems, words)]
    if len(names) < 2 or len(asked) != 1:
        return None
    field, _, getter = asked[0]
    groups: dict[str, list[str]] = {}
    for name in names:
        value = getter(design.catalogue.by_name[name]) or NOT_GIVEN
        groups.setdefault(value, []).append(label_of(design, name))
    parts = []
    for value, labels in groups.items():
        who = " and ".join(labels) if len(labels) == 2 else ", ".join(labels)
        parts.append(f"{who}: {field} not given in the catalogue (null)" if value == NOT_GIVEN else f"{who}: {field} {value}")
    refs = [pointer_ref(design.catalogue.key, design.catalogue.by_name[name].pointer) for name in names]
    keys = ([NOT_GIVEN] if NOT_GIVEN in groups else []) + [design.catalogue.by_name[name].description for name in names
                                                           if design.catalogue.by_name[name].description]
    return fact("catalogue shared field", "; ".join(parts) + ".", refs, keys[:4])


def label_of(design: Design, name: str) -> str:
    return label(design.catalogue, name)


def catalogue(design: Design, part: Part, w: Words) -> list[Fact]:
    """The facts of the catalogue kind: the named variables first, else the data-set fields the part asks about, then
    the counts by role."""
    by_name = design.catalogue.by_name
    named = []
    for name in part.m.variables[:w.max_listed_variables]:
        item = by_name[name]
        found = variable_fact(item)
        named.append(Fact(found.topic, found.name, found.value, found.unit,
                          (pointer_ref(design.catalogue.key, item.pointer),), found.note, found.sentence, found.keys))
    fields = field_facts(design, part, w)
    asked = cue(part.text, stems_of(part.text), [*w.count_words, *w.dataset_words]) or not named
    counts = [role_counts(design)] if asked else []
    shared = _shared_field(design, part, w)
    return [*([shared] if shared else []), *named, *fields, *counts]
