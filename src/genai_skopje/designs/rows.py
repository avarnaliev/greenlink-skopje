"""Row work shared by the fact functions: values of a table, the rows that meet conditions, grouping."""

from collections import defaultdict
from collections.abc import Iterable, Sequence

from genai_skopje.designs.entities import Condition
from genai_skopje.designs.load import Row, Table

_OPS = {"=": lambda a, b: a == b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b}


def value_of(table: Table, row: Row, name: str) -> float | None:
    index = table.index(name)
    return None if index is None else row.values[index]


def text_of(table: Table, row: Row, name: str) -> str:
    index = table.index(name)
    return "" if index is None else row.texts[index]


def meets(table: Table, row: Row, condition: Condition) -> bool:
    """Whether the row meets a condition or comparator; a blank value or a variable not in the table never does."""
    found = value_of(table, row, condition.variable)
    return found is not None and _OPS[condition.op](found, condition.value)


def select(table: Table, conditions: Iterable[Condition] = ()) -> list[Row]:
    """The rows that meet every condition (in file order); all the rows without any."""
    wanted = list(conditions)
    return [row for row in table.rows if all(meets(table, row, item) for item in wanted)]


def distinct(table: Table, rows: Sequence[Row], name: str) -> list[float]:
    """The distinct values of a variable in the rows, ascending (blanks left out)."""
    index = table.index(name)
    if index is None:
        return []
    return sorted({row.values[index] for row in rows if row.values[index] is not None})


def group_by(table: Table, rows: Sequence[Row], names: Sequence[str]) -> dict[tuple, list[Row]]:
    """The rows by the tuple of values of the variables (first appearance order)."""
    indexes = [table.index(name) for name in names]
    groups: dict[tuple, list[Row]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.values[i] for i in indexes if i is not None)].append(row)
    return dict(groups)
