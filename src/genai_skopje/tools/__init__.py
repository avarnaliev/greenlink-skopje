"""The contract between the answering agent and the structured data tools (#678, 19.11.2026): the catalogue of a
source, lookups, operations, their results and errors, and the plan the model returns.

    schema = plan_schema(settings)            # the model server's `format`
    plan = parse_plan(data, catalogues, question, settings)    # a Plan, or a tuple of ToolError
    text = error_text(error, settings)        # what the model reads; error.log_code what the run log keeps
    shown = catalogue_text(catalogue)         # what the model reads of a catalogue, and what the fitter sizes

The tool packages implement CatalogueProvider, LookupExecutor and OperationExecutor and register their executors by
name (check_executors). Standard library only; no model is called here.
"""

from genai_skopje.tools.config import ToolSettings, load_tool_settings
from genai_skopje.tools.contract import (ANSWER_FORMATS, LOOKUP_KINDS, OPERATIONS, TOOL_ERROR_KINDS, VALUE_MODES,
                                         AnswerSpec, CatalogueProvider, CellLookup, Cited, ColumnLabel, ColumnLookup,
                                         FieldCatalogue, FieldLookup, Geometry, LookupExecutor, LookupResult,
                                         NoteEntry, NoteLookup, Operand, OperationExecutor, OperationResult,
                                         OperationStep, Plan, QuestionNumber, RecordLookup, RowLabel, RowLookup,
                                         Series, SheetBlock, SheetCatalogue, Signature, SourceCatalogue, Subject,
                                         TableCatalogue, ToolError, Value, check_executors, error_text, note_entry,
                                         shared_subject)
from genai_skopje.tools.plan import closest_labels, label_key, parse_plan, plan_schema, question_numbers
from genai_skopje.tools.text import catalogue_text

__all__ = ["ANSWER_FORMATS", "LOOKUP_KINDS", "OPERATIONS", "TOOL_ERROR_KINDS", "VALUE_MODES", "AnswerSpec",
           "CatalogueProvider", "CellLookup", "Cited", "ColumnLabel", "ColumnLookup", "FieldCatalogue", "FieldLookup",
           "Geometry", "LookupExecutor", "LookupResult", "NoteLookup", "Operand", "OperationExecutor",
           "OperationResult", "OperationStep", "Plan", "QuestionNumber", "RecordLookup", "RowLabel", "RowLookup",
           "Series", "SheetBlock", "SheetCatalogue", "Signature", "SourceCatalogue", "TableCatalogue", "ToolError",
           "ToolSettings", "Value", "check_executors", "closest_labels", "error_text", "label_key",
           "load_tool_settings", "parse_plan", "plan_schema", "question_numbers", "NoteEntry", "note_entry",
           "shared_subject", "Subject", "catalogue_text"]
