"""What the agent and the tool packages import from genai_skopje.tools (#678 plan, 19.11.2026): the names stay, so
the tool packages can build against them in parallel."""

import inspect

from genai_skopje import tools


def test_the_package_gives_the_contract() -> None:
    assert set(tools.__all__) == {
        "ANSWER_FORMATS", "LOOKUP_KINDS", "OPERATIONS", "TOOL_ERROR_KINDS", "VALUE_MODES", "AnswerSpec",
        "CatalogueProvider", "CellLookup", "Cited", "ColumnLabel", "ColumnLookup", "FieldCatalogue", "FieldLookup",
        "Geometry", "LookupExecutor", "LookupResult", "NoteLookup", "Operand", "OperationExecutor",
        "OperationResult", "OperationStep", "Plan", "QuestionNumber", "RecordLookup", "RowLabel", "RowLookup",
        "Series", "SheetBlock", "SheetCatalogue", "Signature", "SourceCatalogue", "TableCatalogue", "ToolError",
        "ToolSettings", "Value", "check_executors", "closest_labels", "error_text", "label_key",
        "load_tool_settings", "parse_plan", "plan_schema", "question_numbers", "NoteEntry", "note_entry",
        "shared_subject", "Subject", "catalogue_text"}
    assert all(hasattr(tools, name) for name in tools.__all__)


def test_parse_plan_keeps_its_signature() -> None:
    assert list(inspect.signature(tools.parse_plan).parameters) == ["data", "catalogues", "question", "settings"]


def test_the_package_gives_the_notes_and_labels_of_review_round_1() -> None:
    assert {"NoteEntry", "note_entry", "shared_subject", "Subject"} <= set(tools.__all__)


def test_lookups_and_operations_get_the_plan_s_value_mode() -> None:
    # Review round 2 of 19.11.2026: an operation reads a cell's stored or shown number as the plan says.
    assert list(inspect.signature(tools.LookupExecutor.__call__).parameters) == ["self", "step", "catalogue", "values"]
    assert list(inspect.signature(tools.OperationExecutor.__call__).parameters) == ["self", "step", "operands",
                                                                                     "values"]
