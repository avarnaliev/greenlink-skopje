"""What a question about a tree register mentions (family K02, 1.12.2026): ids of records (exact values of the key
field), genus names (exact values of a genus field), the fields it names, a coordinate box, a radius, a range of years,
a reference year, count and share thresholds, a quoted value, clock times with offsets, and the decimals it asks.
Every value comes from the question at answer time and is checked against the register where it can be."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from genai_skopje.trees.load import Lexicon, Register, roles_in_text

_TOKEN = re.compile(r"[\w:.\-]+")
_NUMBER = r"(\d+(?:[.,]\d+)?)"
_LE = r"(?:≤|<=|=<|<|⩽)"
_BOX_AXIS = r"{n}\s*{le}\s*{axis}\s*{le}\s*{n}"
_BETWEEN = r"{axis}\w*\s+(?:between|from)\s+{n}\s+(?:and|to)\s+{n}"
_RADIUS = re.compile(rf"{_NUMBER}\s*(?:m|metres|meters|metre|meter)\b", re.I)
_YEARS = re.compile(r"\b(?:from|between)\s+(\d{4})\s+(?:through|to|until|and|thru)\s+(\d{4})\b|\b(\d{4})\s*[-–]\s*(\d{4})\b",
                    re.I)
_MINUS_YEAR = re.compile(r"\b(\d{4})\s+minus\b|\bminus\s+(?:the\s+)?\w+\s+(?:from\s+)?(\d{4})\b", re.I)
_QUOTED = re.compile(r"[\"“”'‘’]([^\"“”'‘’]{1,40})[\"“”'‘’]")
_TIME = re.compile(r"\b(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)\s*(Z|[+-]\d{2}:?\d{2})", re.I)
_TURNED = {"lt": "ge", "ge": "lt", "gt": "le", "le": "gt"}
_DECIMALS = re.compile(r"\b(\w+)\s+decimals?\b", re.I)


@dataclass(frozen=True)
class Box:
    x0: float
    x1: float
    y0: float
    y1: float


@dataclass(frozen=True)
class Mentions:
    ids: tuple[str, ...] = ()
    genera: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    box: Box | None = None
    radius: float | None = None
    years: tuple[int, int] | None = None
    reference_year: int | None = None
    min_count: int | None = None
    max_share: float | None = None
    min_share: float | None = None
    quoted: tuple[str, ...] = ()
    times: tuple[datetime, ...] = ()
    time_texts: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()
    layers: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)
    # A limit is strict ("below", "more than") or not ("at most", "at least"); a count limit has a maximum as well.
    min_count_strict: bool = False
    max_count: int | None = None
    max_count_strict: bool = False
    max_share_strict: bool = False
    min_share_strict: bool = False
    fid: bool = False  # the question names the integer key column of a GeoPackage table


def _num(text: str) -> float:
    return float(text.replace(",", "."))


def number_word(text: str, lexicon: Lexicon) -> int | None:
    text = text.lower()
    if text.isdigit():
        return int(text)
    return lexicon.numbers.get(text)


def decimals(text: str, lexicon: Lexicon, default: int = 2) -> int:
    """The decimals a text asks ("to three decimals", "six decimals"), else `default`."""
    for match in _DECIMALS.finditer(text):
        value = number_word(match[1], lexicon)
        if value is not None and value <= 12:
            return value
    return default


def find_box(text: str) -> Box | None:
    def axis(names: str) -> tuple[float, float] | None:
        for pattern in (_BOX_AXIS, _BETWEEN):
            match = re.search(pattern.format(n=_NUMBER, le=_LE, axis=names), text, re.I)
            if match:
                a, b = _num(match[1]), _num(match[2])
                return min(a, b), max(a, b)
        return None

    x = axis(r"(?:easting|east|x)")
    y = axis(r"(?:northing|north|y)")
    return Box(x[0], x[1], y[0], y[1]) if x and y else None


def find_times(text: str) -> tuple[list[datetime], list[str]]:
    """Clock times with an offset ("09:15:30.250+02:00", "07:15:30.500Z") as aware datetimes on one nominal date."""
    found, texts = [], []
    for match in _TIME.finditer(text):
        hours, minutes, seconds, zone = int(match[1]), int(match[2]), float(match[3]), match[4].upper()
        if zone == "Z":
            offset = timedelta(0)
        else:
            sign = -1 if zone[0] == "-" else 1
            digits = zone[1:].replace(":", "")
            offset = sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        base = datetime(2000, 1, 1, hours, minutes, tzinfo=timezone(offset))
        found.append(base + timedelta(seconds=seconds))
        texts.append(match[0])
    return found, texts


def field_mentions(text: str, register: Register, lexicon: Lexicon) -> tuple[list[str], list[str]]:
    """The fields a text names: by their exact name, and the roles it names in plain words (lexicon [roles])."""
    lowered = text.lower()
    tokens = set(_TOKEN.findall(lowered))
    names = [name for name in register.docs if name.lower() in tokens]
    for layer in register.layers:
        for name in (layer.records[0].values if layer.records else {}):
            if name.lower() in tokens and name not in names:
                names.append(name)
    roles = roles_in_text(text, lexicon)
    by_name = {field_name: role for role, field_name in register.roles.items()}
    for name in names:
        if name in by_name and by_name[name] not in roles:
            roles.append(by_name[name])
    return names, roles


def formats_of(text: str, lexicon: Lexicon) -> tuple[str, ...]:
    """The file formats a text names (lexicon [formats]), in the order of the lexicon."""
    tokens = set(re.findall(r"[^\W_]+", text.lower()))
    return tuple(name for name, names in lexicon.formats.items() if tokens & set(names))


def layers_of(text: str, lexicon: Lexicon) -> tuple[str, ...]:
    """The kinds of layers a text names (lexicon [layers]), singular or plural."""
    tokens = set(re.findall(r"[^\W_]+", text.lower()))
    return tuple(kind for kind, names in lexicon.layers.items()
                 if any(name in tokens or f"{name}s" in tokens for name in names))


def _find_radius(text: str, lexicon: Lexicon) -> float | None:
    """The "N m" that follows a word that opens a radius right after it: at most three plain words and one other
    number with its unit between ("within 20 m", "within a radius of 20 m"). An "N m" before the word or further from
    it, such as a height, is not a radius; None when no word has one."""
    opener = r"\b(?:" + "|".join(map(re.escape, lexicon.radius_words)) + r")\b"
    between = r"(?:\s+[^\W\d_]+){0,3}(?:\s+\d+(?:[.,]\d+)?\s*[^\W\d_]+)?\s*"
    match = re.search(opener + between + _RADIUS.pattern, text, re.I)
    return _num(match[1]) if match else None


def _phrases(lexicon: Lexicon, name: str, after: bool) -> str:
    found = [phrase for phrase in lexicon.comparison[name] if phrase.startswith("or ") == after]
    return "|".join(re.escape(phrase) for phrase in sorted(found, key=len, reverse=True))


def _limits(text: str, lexicon: Lexicon, unit: str, number: str, convert):
    """The first lower and the first upper limit a text puts on a quantity (`number` then `unit`): ((value, strict),
    (value, strict)). "below", "under" and "less than" are strict upper limits, "above", "over" and "more than" strict
    lower ones; "at least" and "or more" are lower limits and "at most", "up to" and "or less" upper ones. "no" or "not"
    right before a phrase turns it over: below <-> at least, above <-> at most."""
    at_end: dict[int, tuple[int, str, float]] = {}  # the phrase that starts first wins ("no less than" over "less than")
    for name in ("lt", "gt", "ge", "le"):
        before, after = _phrases(lexicon, name, False), _phrases(lexicon, name, True)
        patterns = []
        if before:
            patterns.append(rf"(?<![\w<>≤≥=⩽])(?P<neg>(?:no|not)\s+)?(?:{before})\s*(?P<n>{number}){unit}")
        if after:
            patterns.append(rf"(?P<n>{number}){unit}\s*(?:{after})\b")
        for pattern in patterns:
            for match in re.finditer(rf"(?=(?P<all>{pattern}))", text, re.I):  # overlapping: any word may be the number
                value, end = convert(match["n"]), match.start("all") + len(match["all"])
                if value is not None and (end not in at_end or match.start() < at_end[end][0]):
                    at_end[end] = (match.start(), _TURNED[name] if match.groupdict().get("neg") else name, value)
    found: dict[str, tuple[bool, float]] = {}
    for _, name, value in sorted(at_end.values()):
        found.setdefault("upper" if name in ("lt", "le") else "lower", (name in ("lt", "gt"), value))
    lower, upper = found.get("lower"), found.get("upper")
    return ((lower[1], lower[0]) if lower else (None, False)), ((upper[1], upper[0]) if upper else (None, False))


def _count_limits(text: str, lexicon: Lexicon):
    """Limits on a number of records ("at least three street-tree records", "fewer than 40 trees")."""
    nouns = "|".join(map(re.escape, lexicon.record_nouns))
    unit = rf"\s+(?:[\w-]+\s+){{0,2}}(?:{nouns})\b"
    (low, low_strict), (high, high_strict) = _limits(text, lexicon, unit, r"\w+",
                                                     lambda word: number_word(word, lexicon))
    return (low, low_strict), (high, high_strict)


def _names_fid(text: str, register: Register) -> bool:
    tokens = set(_TOKEN.findall(text.lower()))
    return any(info.fid_column and info.fid_column.lower() in tokens
               for layer in register.layers for info in layer.files)


def extract(question: str, register: Register, lexicon: Lexicon) -> Mentions:
    key = register.key
    ids_known = {str(r.values.get(key)) for r in register.records()}
    ids = []
    for token in _TOKEN.findall(question):
        token = token.strip(".,:;-")
        if token in ids_known and token not in ids:
            ids.append(token)
    genus_values = {}
    for role in ("genus_latin", "genus_local"):
        name = register.roles.get(role)
        if name:
            for record in register.records():
                value = record.values.get(name)
                if isinstance(value, str) and value:
                    genus_values.setdefault(value.lower(), value)
    genera = []
    for word in re.findall(r"[^\W\d_]+", question):
        hit = genus_values.get(word.lower())
        if hit and hit not in genera and word[0].isupper():
            genera.append(hit)
    names, roles = field_mentions(question, register, lexicon)
    radius = _find_radius(question, lexicon)
    years = None
    if (match := _YEARS.search(question)) is not None:
        a, b = (int(match[1]), int(match[2])) if match[1] else (int(match[3]), int(match[4]))
        years = (min(a, b), max(a, b))
    reference = None
    if (match := _MINUS_YEAR.search(question)) is not None:
        reference = int(match[1] or match[2])
    (min_count, min_count_strict), (max_count, max_count_strict) = _count_limits(question, lexicon)
    (min_share, min_share_strict), (max_share, max_share_strict) = _limits(question, lexicon, r"\s*%", r"\d+(?:[.,]\d+)?", _num)
    times, texts = find_times(question)
    quoted = tuple(item.strip() for item in _QUOTED.findall(question) if item.strip())
    return Mentions(tuple(ids), tuple(genera), tuple(names), tuple(roles), find_box(question), radius, years, reference,
                    min_count, max_share, min_share, quoted, tuple(times), tuple(texts), formats_of(question, lexicon),
                    layers_of(question, lexicon), {}, min_count_strict, max_count, max_count_strict, max_share_strict,
                    min_share_strict, _names_fid(question, register))
