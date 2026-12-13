"""The answering settings (package D2, 16.11.2026): settings.toml of this package, with `[answering]` of the local
config file over them. Read like the other settings, and with the same ConfigError.

load_run_settings reads every section a run uses (model, answering, packing, retrieval, readers, the tools of the
agent since #680, and the image descriptions since round 013) and refuses settings whose largest prompt cannot fit
the context: the instructions, the question and
the packing budgets must fit next to the generated tokens and the margin (model.config.check_context_reserve), and so
must the agent's listing of stage 1 next to the tokens of its call. The agent's default decimals are at most those a
plan may ask for, and its reserved calls leave it one. The settings hash and the run line count the prompts a run can
use: the agent's only when the agent is on (review round 1, 20.11.2026).

A cloud job carries the local tables of JOB_SECTIONS (local_sections); on the machine config_text writes them into a
config file that the same loaders read (the owner's decision of 16.11.2026)."""

import json
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from importlib import resources
from pathlib import Path

from genai_skopje.answering import prompts as prompts_module
from genai_skopje.answering.lexicon import lexicon_path, lexicon_sha256, load_lexicon
from genai_skopje.answering.prompts import (AGENT_PROMPTS, ANSWER_CHECK_PROMPT, CHOOSE_LINKS_PROMPTS,
                                            FAMILY_PROMPTS, GTFS_PROMPTS, PERIOD_PROMPTS, PROGRAM_PARTS_PROMPTS,
                                            SQL_PROMPTS, TABLES_PROMPTS, UNDERSTAND_PROMPTS,
                                            UNDERSTAND_SUBPHASE_PROMPTS)
from genai_skopje.budget import MAX_CALLS, MAX_GENERATED_TOKENS, settings_hash
from genai_skopje.config import (SETTINGS_FILE, ConfigError, ReaderSettings, _read_config, _table,
                                 load_reader_settings)
from genai_skopje.model.config import ModelSettings, check_context_reserve, load_model_settings
from genai_skopje.packing.config import PackingSettings, load_packing_settings
from genai_skopje.packing.follow import LATER_KINDS
from genai_skopje.retrieval.config import RetrievalSettings, load_retrieval_settings
from genai_skopje.tools.config import ToolSettings, load_tool_settings
from genai_skopje.vision.config import VisionSettings, load_vision_settings

_ANSWERING = "answering"
# The kinds of request packing knows; it answers the later ones not_yet.
KNOWN_KINDS = ("sheet", "cells", *LATER_KINDS)
# The tables of the local config that go with a cloud job; the model's pins go apart (the owner's decision of
# 16.11.2026); [tools] since #680 (the owner's yes of 20.11.2026).
JOB_SECTIONS = ("answering", "packing", "retrieval", "readers", "tools")
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
# The name of the lexicon's SHA256 among the prompt hashes of the run line.
LEXICON_HASH = "understand_lexicon"
UNDERSTAND_MODES = ("off", "single", "subphases")
UNDERSTAND_FALLBACKS = ("monolithic_if_early", "none")
_ENUMS = {"family_value_guard_mode": ("replace", "append", "value"), "family_value_guard_need": ("any", "all"), "family_answer_mode": ("model", "program", "select"), "understand_mode": UNDERSTAND_MODES, "understand_fallback": UNDERSTAND_FALLBACKS}


@dataclass(frozen=True)
class AnsweringSettings:
    """See settings.toml of this package for each one."""
    max_calls_per_question: int
    format_retries: int
    request_kinds: tuple[str, ...]
    max_answer_chars: int
    max_claim_chars: int
    max_citations: int
    no_source_text: str
    unanswered_text: str
    max_consecutive_failures: int
    agent: bool
    sql_agent: bool
    sql_think: bool
    sql_think_first_turn_only: bool
    sql_think_length_fallback: bool
    sql_think_force_close: bool
    sql_think_temperature: float
    sql_think_top_p: float
    sql_think_top_k: int
    sql_max_steps: int
    sql_max_rows: int
    sql_timeout_ms: int
    sql_schema_max_tokens: int
    sql_history_max_tokens: int
    sql_sample_rows: int
    sql_max_tokens: int
    sql_think_max_tokens: int
    sql_max_attach_sources: int
    sql_progress_steps: int
    sql_max_row_cites: int
    sql_max_statements: int
    sql_max_sql_length: int
    sql_max_value_bytes: int
    sql_max_result_bytes: int
    sql_distinct_max_rows: int
    sql_distinct_max_values: int
    sql_distinct_max_cols: int
    sql_distinct_max_val_chars: int
    sql_cell_max_chars: int
    sql_result_cell_max_chars: int
    sql_sample_max_cols: int
    sql_wide_table_cols: int
    sql_schema_max_full_tables: int
    sql_schema_max_full_cols: int
    sql_schema_max_tables_per_source: int
    sql_wide_keep_head_cols: int
    sql_wide_keep_tail_cols: int
    sql_wide_keep_text_cols: int
    sql_expr_depth_limit: int
    sql_wkt_sniff_rows: int
    sql_history_tight_min_tokens: int
    sql_history_tight_divisor: int
    sql_empty_hint_max_tables: int
    sql_empty_hint_max_cols: int
    sql_empty_hint_max_vals: int
    sql_empty_hint_max_chars: int
    sql_link_max_cands: int
    sql_link_max_tables: int
    sql_link_max_cols: int
    sql_link_max_val_chars: int
    sql_link_max_vm_steps: int
    sql_execute_max_vm_steps: int
    sql_join_min_shared: int
    sql_join_min_overlap: float
    sql_rank_idf_smooth: float
    sql_rank_bm25_k1: float
    sql_rank_bm25_b: float
    sql_rank_head_weight: float
    sql_rank_col_weight: float
    sql_rank_val_weight: float
    sql_rank_companion_weight: float
    sql_rank_hit_weight: float
    sql_rank_twin_diff_weight: float
    sql_twin_col_jaccard: float
    sql_twin_tie_margin: float
    sql_twin_max_tied: int
    sql_companion_max_tokens: int
    sql_companion_max_excerpts: int
    sql_companion_excerpt_chars: int
    sql_value_match_scan_max_cols: int
    sql_value_match_max_values: int
    sql_value_match_max_val_chars: int
    sql_value_match_max_cols: int
    sql_value_match_max_samples: int
    sql_rank_extra_weight: float
    sql_rank_meta_penalty: float
    sql_schema_full_budget_share: float
    sql_value_linking: bool
    sql_distinct_sample_rows: int
    sql_compact_max_cols: int
    sql_compact_title_chars: int
    sql_error_max_cols: int
    sql_manifest_cell_max_chars: int
    sql_index_min_rows: int
    sql_index_max_cols: int
    sql_index_large_rows: int
    sql_index_large_max_cols: int
    sql_gtfs_max_span_days: int
    sql_key_exact_names: tuple[str, ...]
    sql_key_suffixes: tuple[str, ...]
    sql_key_prefixes: tuple[str, ...]
    sql_ifc_max_entities: int
    sql_ifc_max_properties: int
    sql_ifc_max_quantities: int
    sql_ifc_max_relations: int
    sql_multipart: bool
    sql_multipart_max_parts: int
    sql_multipart_min_calls_per_part: int
    sql_multipart_max_calls_per_part: int
    sql_multipart_synthesis_calls: int
    sql_doc_passages: bool
    sql_doc_max_passages: int
    sql_doc_max_passages_per_source: int
    sql_doc_passage_max_chars: int
    sql_doc_max_tokens: int
    sql_doc_max_source_bytes: int
    sql_doc_max_text_chars: int
    sql_html_tables: bool
    sql_gtfs_trips: bool
    sql_pdf_tables: bool
    pack_reject_bare_yes_no: bool
    select_max_sheets: int
    select_listing_max_tokens: int
    select_title_chars: int
    select_max_tokens: int
    plan_max_tokens: int
    plan_think: bool
    plan_think_max_tokens: int
    plan_revisions: int
    fallback_reserve_calls: int
    fallback_reserve_tokens: int
    answer_default_decimals: int
    answer_max_list_items: int
    trace: bool
    # Package A (25.11.2026): the deterministic checks of an answer, the date notes and the ranking of sources.
    answer_check: bool
    answer_check_repairs: int
    answer_check_soft: bool
    sql_date_notes: bool
    sql_source_ranking: bool
    sql_source_rank_boost: float
    sql_date_notes_max_lines: int
    # Package E4 (29.11.2026): among several GTFS feeds, the one whose period holds the question's dates comes first.
    sql_gtfs_feed_by_date: bool
    # Package B (25.11.2026): fewer zero answers from dates compared as text, failing SQL, arithmetic done outside SQL
    # and give-ups while SQL returned rows.
    sql_date_iso_columns: bool
    question_values: bool
    expected_answer_type: bool
    sql_auto_repair: bool
    sql_auto_repair_column_similarity: float
    # Package E2 (29.11.2026): a wide sheet's column written another way.
    sql_auto_repair_wide_columns: bool
    sql_auto_repair_wide_hint_max_columns: int
    # Package E1 (29.11.2026): a SELECT with no row gets the conditions that empty it, and a fix without a model call.
    sql_empty_diagnose: bool
    sql_empty_diagnose_max_values: int
    sql_empty_diagnose_max_distinct: int
    share_hundred_hint: bool
    share_hundred_column_words: tuple[str, ...]
    answer_check_number_from_sql: bool
    answer_check_gave_up_with_rows: bool
    answer_check_give_up_phrases: tuple[str, ...]
    answer_check_question_types: bool
    # Package B2 (27.11.2026): the "Expected answer" line names every part a question asks for.
    expected_answer_parts: bool
    # Package B2 (27.11.2026): a share of exactly 100 % or 0 % is sent back once, marked share_whole_or_none.
    answer_check_share_extreme: bool
    answer_check_share_words: tuple[str, ...]
    answer_check_share_unbounded_words: tuple[str, ...]
    # Package B2, the approach after review 3 (decision of 27.11.2026): the question words that start a part.
    expected_answer_part_words: tuple[str, ...]
    # Package E3 (29.11.2026): a share of 100 % or 0 % from one table with a WHERE gets the counts of the program.
    sql_share_denominator_fix: bool
    # Package D1 (25.11.2026): the understanding phase, one call (with its retries) before the SQL turns.
    sql_understand: bool
    understand_max_tokens: int
    understand_max_attempts: int
    understand_lexicon: str
    # Package C (25.11.2026): long-table detection and wide views, spatial SQLite functions, and GTFS key indexes.
    sql_long_tables: bool
    sql_long_table_views: bool
    sql_long_view_max_rows: int
    sql_long_max_keys: int
    sql_long_max_wide_cols: int
    sql_long_max_eav_cols: int
    sql_long_max_ent_cands: int
    sql_long_year_min_ratio: float
    sql_long_year_min_distinct: float
    sql_long_eav_min_ratio: float
    sql_long_eav_min_distinct: float
    sql_long_eav_min_avg_keys: float
    sql_long_eav_min_grid_fill: float
    sql_long_eav_min_repeat_share: float
    sql_spatial_functions: bool
    sql_spatial_max_seg_ops: int
    sql_spatial_cache_max_vertices: int
    sql_spatial_geodesic_fine_pairs: int
    sql_spatial_bare_proj_min_coord: float
    sql_gtfs_indexes: bool
    # Package D3 (decision of 26.11.2026): deterministic pre-SQL data-shape notes and structured facts for D4.
    sql_shape_notes: bool
    sql_shape_notes_max_chars: int
    sql_shape_notes_max_lines: int
    sql_shape_notes_max_tokens: int
    sql_shape_notes_sample_rows: int
    sql_shape_notes_max_tables: int
    sql_shape_notes_max_code_values: int
    sql_shape_notes_total_tol: float
    sql_shape_notes_vm_steps: int
    sql_shape_notes_total_vm_steps: int
    sql_shape_notes_max_queries: int
    sql_shape_notes_probe_rows: int
    sql_shape_notes_total_max_group_rows: int
    sql_shape_notes_total_col_min_share: float
    sql_shape_notes_text_num_min_share: float
    sql_shape_notes_text_clean_min_share: float
    sql_shape_notes_active_null_min_share: float
    sql_shape_notes_m2o_max_distinct_share: float
    # Audit notes of the tables (family F02 as a help of the SQL agent, 1.12.2026): a few plain sentences about the
    # grid, the agreement, the identities and the indexes of the active tables, next to the data-shape notes.
    sql_audit_notes: bool
    sql_audit_notes_max_chars: int
    sql_audit_notes_max_rows: int
    sql_audit_notes_max_seconds: float
    # Package D4 (decision of 27.11.2026): deterministic SQL plan execution over D1 + verified D3 facts.
    sql_plan_execute: bool
    sql_plan_answer_only: bool
    sql_plan_max_parts: int
    # Package D1-P (27.11.2026): subphased Phase-1 mode, per-subphase token/part caps, and early fallback policy.
    understand_mode: str
    understand_subphase_max_calls: int
    understand_subphase_max_tokens: int
    understand_subphase_retries: int
    understand_p3_max_tokens: int
    understand_p4_max_tokens: int
    understand_p5_max_tokens: int
    understand_p3_max_parts: int
    understand_quote_max_chars: int
    understand_sub_early_call_limit: int
    understand_sub_max_tables: int
    understand_sub_max_cols: int
    understand_max_decimals: int
    understand_fallback: str
    # Phases 2 and 3 (experiment of 29.11.2026): the program proposes the parts of the answer and the op of each, the
    # model only chooses among its candidates, and D1 fills them.
    sql_program_parts: bool
    program_parts_max_tokens: int
    program_parts_attempts: int
    program_parts_max_candidates: int
    program_parts_requests: tuple[str, ...]
    program_parts_name_requests: tuple[str, ...]
    program_parts_references: tuple[str, ...]
    program_parts_possessives: tuple[str, ...]
    program_parts_plural: tuple[str, ...]
    program_parts_percent_words: tuple[str, ...]
    program_parts_conditions: tuple[str, ...]
    program_parts_mode_words: tuple[str, ...]
    program_parts_determiners: tuple[str, ...]
    program_parts_respectively: tuple[str, ...]
    program_parts_min_words: tuple[str, ...]
    program_parts_and_prepositions: tuple[str, ...]
    program_parts_measure_questions: tuple[str, ...]
    program_parts_comma_do: tuple[str, ...]
    program_parts_comma_noun: tuple[str, ...]
    program_parts_points_words: tuple[str, ...]
    program_parts_both_words: tuple[str, ...]
    program_parts_each_words: tuple[str, ...]
    program_parts_comparison_words: tuple[str, ...]
    program_parts_scope_stop_words: tuple[str, ...]
    program_parts_imperatives: tuple[str, ...]
    program_parts_entity_words: tuple[str, ...]
    program_parts_value_entity_words: tuple[str, ...]
    program_parts_amount_words: tuple[str, ...]
    program_parts_do_words: tuple[str, ...]
    check_format_words: tuple[str, ...]
    check_time_units: tuple[str, ...]
    check_state_verbs: tuple[str, ...]
    check_count_words: tuple[str, ...]
    check_decimal_words: tuple[str, ...]
    check_whole_words: tuple[str, ...]
    check_whole_units: tuple[str, ...]
    check_to_words: tuple[str, ...]
    # Phases 5 and 6 (the owner's design of 29.11.2026): the model chooses tables, columns and values offered.
    sql_choose_links: bool
    choose_links_top_tables: int
    choose_links_table_cols: int
    choose_links_max_columns: int
    choose_links_max_values: int
    choose_links_samples: int
    choose_links_p5_max_tokens: int
    choose_links_p6_max_tokens: int
    choose_links_attempts: int
    choose_links_jokers: int
    choose_links_view_rows: int
    choose_links_allow_unshared: bool
    choose_links_date_words: tuple[str, ...]
    # The program's periods (the owner's design of 29.11.2026; exp/p4): read from the question, picked by one call.
    sql_program_periods: bool
    program_periods_max_tokens: int
    program_periods_attempts: int
    program_periods_min_year: int
    program_periods_max_year: int
    # The families of facts (experiment, 30.11.2026): the generic limits (family_*), the flag of each family and the
    # settings of the GTFS family (gtfs_*); see settings.toml.
    family_gtfs: bool
    family_series: bool
    # Family K02 (1.12.2026, experiment): point registers of trees in GeoJSON, GML and GeoPackage (trees/).
    family_trees: bool
    family_georeg: bool
    family_snapshots: bool
    # Family K03 (1.12.2026, experiment): GeoJSON FeatureCollections with a CKAN catalogue record (geocat/).
    family_geocat: bool
    family_max_calls: int
    gtfs_pick: bool
    gtfs_pick_max_tokens: int
    family_answer_max_tokens: int
    family_think: bool
    gtfs_max_file_bytes: int
    gtfs_max_rows: int
    gtfs_max_stop_time_rows: int
    gtfs_max_entities: int
    gtfs_fact_limit: int
    gtfs_date_list_limit: int
    gtfs_small_table_rows: int
    gtfs_child_limit: int
    gtfs_overview_limit: int
    gtfs_exception_dates_max: int
    family_sheet_max_chars: int
    family_guide_max_chars: int
    family_refs_per_fact: int
    gtfs_min_name_chars: int
    gtfs_id_words: tuple[str, ...]
    gtfs_words_entrance: tuple[str, ...]
    gtfs_words_platform: tuple[str, ...]
    gtfs_words_boarding_area: tuple[str, ...]
    gtfs_words_generic_node: tuple[str, ...]
    gtfs_words_station: tuple[str, ...]
    gtfs_units_m: tuple[str, ...]
    gtfs_units_km: tuple[str, ...]
    gtfs_units_seconds: tuple[str, ...]
    gtfs_units_minutes: tuple[str, ...]
    gtfs_buffer_words: tuple[str, ...]
    gtfs_depart_words: tuple[str, ...]
    gtfs_named_day_words: tuple[str, ...]
    gtfs_mode_words: tuple[str, ...]
    gtfs_feed_words: tuple[str, ...]
    gtfs_menu_noise_words: tuple[str, ...]
    gtfs_path_words: tuple[str, ...]
    gtfs_distance_words: tuple[str, ...]
    gtfs_transfer_words: tuple[str, ...]
    gtfs_duration_words: tuple[str, ...]
    gtfs_compare_words: tuple[str, ...]
    gtfs_role_words: tuple[str, ...]
    gtfs_bike_words: tuple[str, ...]
    gtfs_wheelchair_words: tuple[str, ...]
    gtfs_flag_words: tuple[str, ...]
    gtfs_clock_words: tuple[str, ...]
    gtfs_model_words: tuple[str, ...]
    gtfs_permit_words: tuple[str, ...]
    gtfs_exclude_words: tuple[str, ...]
    gtfs_remove_words: tuple[str, ...]
    gtfs_all_modes_words: tuple[str, ...]
    gtfs_unrestricted_words: tuple[str, ...]
    gtfs_default_words: tuple[str, ...]
    gtfs_mode_names: tuple[str, ...]
    gtfs_link_words: tuple[str, ...]
    gtfs_centre_words: tuple[str, ...]
    gtfs_within_words: tuple[str, ...]
    gtfs_return_words: tuple[str, ...]
    gtfs_which_words: tuple[str, ...]
    gtfs_via_words: tuple[str, ...]
    gtfs_via_end_words: tuple[str, ...]
    gtfs_rank_max_routes: int
    gtfs_holidays: tuple[str, ...]
    gtfs_utc_words: tuple[str, ...]
    gtfs_local_words: tuple[str, ...]
    gtfs_file_words: tuple[str, ...]
    gtfs_pronoun_words: tuple[str, ...]
    gtfs_all_children_words: tuple[str, ...]
    gtfs_active_words: tuple[str, ...]
    gtfs_calendar_words: tuple[str, ...]
    gtfs_label_noise_words: tuple[str, ...]
    family_label_inline_chars: int
    # Skeleton v2 (30.11.2026): the question in parts, the kinds of facts chosen per part, the facts and the answer of
    # each part; see settings.toml.
    family_parts_max: int
    family_kinds_per_part: int
    family_part_facts: int
    family_part_max_tokens: int
    family_kinds_max_tokens: int
    family_stop_words: tuple[str, ...]
    family_abbreviations: tuple[str, ...]
    family_no_facts_note: str
    # Skeleton v2, the second round (30.11.2026): the kinds the program is sure of, an empty sheet, the evidence.
    family_sure_extra: int
    family_kinds_call_when_sure: bool
    family_empty_retry_kinds: int
    family_no_facts_answer: str
    family_evidence_fallback_facts: int
    family_guide_sentences: int
    family_guide_sentence_chars: int
    family_irregular_plurals: tuple[str, ...]
    family_part_pool: int
    family_value_guard: bool
    family_value_guard_top: bool
    family_value_guard_need: str
    family_answer_mode: str
    family_answer_program_providers: tuple[str, ...]
    # Experiment (2.12.2026): in the select mode the kinds the model chose come before the sure kinds of the provider.
    family_select_model_first: bool
    # Experiment (2.12.2026): a program answer longer than this (0: off) or ending in one of these words (empty: off) is
    # refused: the question goes the model way.
    family_program_max_chars: int
    family_program_cut_words: tuple[str, ...]
    # Experiment (2.12.2026): the program writes only from the sure kinds of the provider (see by_part._by_program).
    family_program_sure_only: bool
    family_value_guard_mode: str
    # Experiment (1.12.2026): no addition when the model gave a number of its own and the lacking keys are numbers.
    family_value_guard_skip_numbered: bool
    # The short form of the part answers (1.12.2026): the flag, the note for the model and the limit of the cut.
    family_short_answer: bool
    family_short_note: str
    family_short_max_chars: int
    # A yes/no part (1.12.2026): the flag, the auxiliary verbs that open one and the note for the model.
    family_yes_no_first: bool
    family_yes_no_words: tuple[str, ...]
    family_yes_no_note: str
    # A Recognized may write its own answer with program_answer (P1, 1.12.2026); off, the hook is never called.
    family_program_answer: bool
    # The tables family (experiment, 30.11.2026): the flag, call A (the requests) and its retry, the limits of reading
    # the tables and the documents, and the limits of the facts; see settings.toml.
    family_tables: bool
    tables_requests: bool
    tables_request_max_tokens: int
    tables_request_retry: bool
    tables_max_file_bytes: int
    tables_max_rows: int
    tables_max_tables: int
    tables_docs_max_chars: int
    tables_request_docs_chars: int
    tables_max_list: int
    tables_max_requests: int
    tables_max_groups: int
    tables_text_sources_only: bool
    tables_typed: bool
    tables_part_facts: int
    tables_program_answer: bool
    tables_program_answer_docs: bool
    tables_answer_facts: int
    tables_small_sample: int
    tables_min_documented_share: float
    tables_min_rows: int
    tables_require_part_facts: bool
    # The IFC family (K11, 1.12.2026): flag and settings for IFC model + requirements workbook questions.
    family_ifc: bool
    ifc_max_file_bytes: int
    ifc_max_list_items: int
    ifc_space_words: tuple[str, ...]
    ifc_flat_words: tuple[str, ...]
    ifc_area_words: tuple[str, ...]
    ifc_comma_words: tuple[str, ...]
    ifc_point_words: tuple[str, ...]
    ifc_rate_words: tuple[str, ...]
    ifc_area_unit_words: tuple[str, ...]
    ifc_budget_words: tuple[str, ...]
    ifc_geometry_words: tuple[str, ...]
    ifc_distance_words: tuple[str, ...]
    ifc_height_words: tuple[str, ...]
    ifc_sum_words: tuple[str, ...]
    ifc_count_words: tuple[str, ...]
    ifc_flag_words: tuple[str, ...]
    ifc_workbook_words: tuple[str, ...]
    ifc_energy_words: tuple[str, ...]
    ifc_file_words: tuple[str, ...]
    ifc_unset_values: tuple[str, ...]
    ifc_energy_terms: tuple[str, ...]
    ifc_max_space_faces: int
    ifc_max_space_work: int
    ifc_max_model_work: int
    ifc_example_headers: tuple[str, ...]
    ifc_pset_headers: tuple[str, ...]
    ifc_ref_headers: tuple[str, ...]
    ifc_type_headers: tuple[str, ...]
    ifc_quantity_option_words: tuple[str, ...]
    ifc_name_separators: tuple[str, ...]
    ifc_placeholder_values: tuple[str, ...]
    ifc_book_unreadable_note: str
    # The linked-tables family (F03, 30.11.2026): its flag, the recognition limits, the sheet limits and the request
    # call (linked_ask*, linked_max_requests); see settings.toml.
    family_linked: bool
    family_designs: bool
    linked_min_codebook_entries: int
    linked_max_file_bytes: int
    linked_max_rows: int
    linked_codebook_csv_max_bytes: int
    linked_codebook_max_bytes: int
    linked_match_limit: int
    linked_codebook_fields: int
    linked_codebook_codes: int
    linked_ask: bool
    linked_ask_max_tokens: int
    linked_ask_attempts: int
    linked_max_requests: int
    linked_documents_max_chars: int
    linked_short_sentences: bool
    linked_sentence_max_chars: int
    # The inventory family (K19, 1.12.2026): the flag and its settings (inventory_*); see settings.toml.
    family_inventory: bool
    inventory_min_records: int
    inventory_max_bytes: int
    inventory_code_max_values: int
    inventory_min_value_letters: int
    inventory_negation_window: int
    inventory_list_max: int
    inventory_rules_sentences: int
    inventory_about_chars: int
    inventory_key_words: tuple[str, ...]
    inventory_negation_words: tuple[str, ...]
    inventory_positive_words: tuple[str, ...]
    inventory_zero_words: tuple[str, ...]
    inventory_max_words: tuple[str, ...]
    inventory_min_words: tuple[str, ...]
    inventory_blank_words: tuple[str, ...]
    inventory_auxiliary_words: tuple[str, ...]
    inventory_mean_words: tuple[str, ...]
    inventory_count_words: tuple[str, ...]
    inventory_remove_words: tuple[str, ...]
    inventory_coordinate_words: tuple[str, ...]
    inventory_notes: str
    inventory_blank_strip_chars: str
    inventory_code_words: tuple[str, ...]
    inventory_coordinate_min_letters: int
    inventory_sheet_turns: int
    # The codetables family (CSV registers and their documentation, 1.12.2026); see settings.toml.
    family_codetables: bool
    codetables_max_file_bytes: int
    codetables_distinct_cap: int
    codetables_fallback_encodings: tuple[str, ...]
    codetables_small_table_rows: int
    codetables_coordinate_words: tuple[str, ...]
    codetables_coordinate_pairs: tuple[str, ...]
    codetables_stem_chars: int
    codetables_doc_columns_max: int
    codetables_min_name_chars: int
    codetables_entity_max_distinct: int
    codetables_file_words: tuple[str, ...]
    codetables_code_marks: tuple[str, ...]
    codetables_code_joins: tuple[str, ...]
    codetables_split_max_values: int
    codetables_top_labels: int
    codetables_definition_chars: int
    codetables_join_max_candidates: int
    codetables_join_min_share: float
    codetables_join_noise_words: tuple[str, ...]
    codetables_scope_labels: tuple[str, ...]
    codetables_format_words: tuple[str, ...]
    codetables_values_words: tuple[str, ...]
    codetables_keys_words: tuple[str, ...]
    codetables_pairs_words: tuple[str, ...]
    codetables_counts_words: tuple[str, ...]
    codetables_codes_words: tuple[str, ...]
    codetables_quantity_words: tuple[str, ...]
    codetables_link_words: tuple[str, ...]
    codetables_decline_words: tuple[str, ...]
    codetables_define_words: tuple[str, ...]
    # The record family (1.12.2026, experiment): JSON record tables with their metadata and documents.
    family_records: bool = False
    family_records_max_bytes: int = 67108864
    family_records_max_categories: int = 5000
    family_records_doc_max_chars: int = 40000
    family_records_doc_sentences: int = 2
    family_records_list_values: int = 8
    family_records_decimals: int = 2
    family_records_words: tuple[str, ...] = ()
    family_records_prefix_links: tuple[str, ...] = ("with",)
    family_records_rule_words: tuple[str, ...] = ("rule", "screen", "filter", "criterion", "criteria")
    family_records_rule_operators: tuple[str, ...] = (
        "eq:exactly", "eq:equal to", "eq:equals", "eq:is", "eq:=", "eq:==", "in:in", "in:one of", "in:is one of",
        "in:among", "ne:is not", "ne:not", "ne:other than", "ne:!=", "ne:≠", "lt:<", "lt:below", "lt:under",
        "lt:less than", "le:<=", "le:≤", "le:at most", "gt:>", "gt:above", "gt:over", "gt:more than",
        "gt:greater than", "ge:>=", "ge:≥", "ge:at least", "between:between", "ge:is at least", "le:is at most",
        "lt:is below", "lt:is less than", "gt:is above", "gt:is more than", "gt:is greater than",
        "between:is between", "notin:not in", "notin:is not one of")
    family_records_rule_negations: tuple[str, ...] = (
        "excludes", "exclude", "excluding", "except", "removes", "remove", "without", "not")
    family_records_flat_check_records: int = 50
    family_records_long_text_chars: int = 60
    family_records_fact_value_chars: int = 60
    family_records_top_fields: int = 1
    family_records_band_fields: int = 2
    family_records_rule_followup_fields: int = 1
    family_records_evidence_refs: int = 3
    family_records_date_sample_records: int = 200
    family_records_meta_depth: int = 2
    family_records_min_value_chars: int = 2
    family_records_min_code_chars: int = 4
    family_records_min_stem_chars: int = 4
    family_records_prefix_window_chars: int = 40
    family_records_number_links: tuple[str, ...] = ("code", "value", "class", "of", "=", "equal to")
    family_records_docs_list_fields: int = 3
    family_records_docs_anchor_weights: tuple[str, ...] = ("field:2.0", "value:1.5", "asked:1.5", "table:1.0")
    family_records_accept_guide_parts: bool = True
    family_records_yes_no_words: tuple[str, ...] = (
        "is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would", "will", "may", "might",
        "has", "have", "had")
    family_records_measure_words: tuple[str, ...] = (
        "mean:mean", "mean:average", "mean:averaged", "mean:median", "share:percentage",
        "share:percent", "share:share", "share:proportion", "share:fraction", "share:%", "range:range",
        "range:minimum", "range:min", "zero:zero", "zero:nonzero", "remainder:left",
        "remainder:remainder", "remainder:rest")
    family_records_compare_symbols: tuple[str, ...] = (">=", "<=", "!=", ">", "<", "=", "≥", "≤")
    # The classified-raster family (G2, 1.12.2026): classified GeoTIFFs with vector boundaries and companion docs.
    family_classgrid: bool = False
    classgrid_max_raster_bytes: int = 268435456
    classgrid_max_raster_pixels: int = 250000000
    classgrid_max_geojson_bytes: int = 67108864
    classgrid_max_features: int = 5000
    classgrid_max_doc_bytes: int = 2097152
    classgrid_max_doc_sentences: int = 3
    classgrid_max_int_digits: int = 18
    classgrid_area_words: tuple[str, ...] = ("area", "km2", "km²", "square", "hectare", "hectares", "ha", "surface", "size")
    classgrid_share_words: tuple[str, ...] = ("share", "percent", "percentage", "ratio", "rate", "portion", "pct", "%")
    classgrid_count_words: tuple[str, ...] = ("count", "cells", "pixels", "number", "many")
    classgrid_coverage_words: tuple[str, ...] = ("covered", "coverage", "tile", "tiles", "extent", "gap", "missing", "additional", "extra", "outside", "uncovered", "partial", "incomplete", "overlap", "footprint", "rectangle", "rectangular", "bounding", "box", "window", "unmasked", "mask", "masked", "clipped", "clip", "cutout", "frame")
    classgrid_change_words: tuple[str, ...] = ("larger", "smaller", "change", "changed", "changes", "different", "difference", "differ", "differs", "delta", "shift", "shifted", "move", "moved", "moving", "transition", "transitions", "transitioned", "conversion", "turned", "became", "become", "replaced", "switched", "increase", "increased", "decrease", "decreased", "growth", "expand", "expanded", "shrink", "shrank", "newly", "added", "removed", "loss", "net", "older", "newer", "earlier", "later", "version", "versions", "release", "releases", "snapshot")
    classgrid_transition_words: tuple[str, ...] = ("converting", "conversion", "changed", "change", "shifted", "shift", "shifting", "replaced", "replace", "turned", "turn", "became", "become", "becoming", "moved", "move", "moving", "transitioned", "transition", "transitions", "loss", "switched", "switch", "transformed", "transform", "reclassified", "reclassify")
    classgrid_meta_build_words: tuple[str, ...] = ("metadata", "created", "creation", "build", "built", "timestamp", "timestamps", "produced", "production", "published", "released", "release", "modified", "modification", "generated", "generation", "compiled", "vintage", "provenance", "header", "tag", "tags")
    classgrid_meta_date_words: tuple[str, ...] = ("date", "dates", "represent", "represented", "period", "reference", "version", "versions", "year", "years", "file", "files", "geotiff", "raster", "json", "source", "boundary")
    classgrid_std_datetime_keys: tuple[str, ...] = ("tifftag_datetime",)
    classgrid_scope_words: tuple[str, ...] = ("confidence", "filter", "filtering", "label", "labels", "measures", "measure", "historical", "current", "definition", "meaning", "individual", "actual", "fair", "real", "true", "ground", "landscape", "methodology", "classification", "caveat", "limitation", "limitations", "artifact", "validity", "valid", "reliability")
    classgrid_exclude_words: tuple[str, ...] = ("excluding", "exclude", "excluded", "without", "minus", "omitting", "omit", "drop", "removing", "remove")
    classgrid_include_words: tuple[str, ...] = ("including", "include", "included", "keep", "keeping", "with", "plus", "retaining", "retain")
    classgrid_compare_words: tuple[str, ...] = ("compare", "comparison", "versus", "vs", "side", "both", "rank", "order", "highest", "lowest", "most", "least", "larger", "smaller", "higher", "lower")
    classgrid_direction_words: tuple[str, ...] = ("direction", "side", "sides", "cardinal", "border", "north", "east", "west", "hemisphere")
    classgrid_gain_words: tuple[str, ...] = ("newly", "became", "become", "added", "appear", "appeared", "entered", "joined", "increase", "increased", "expanded", "growth", "inflow")
    classgrid_loss_words: tuple[str, ...] = ("loss", "removed", "former", "left", "exited", "ceased", "dropped", "decrease", "decreased", "shrunk", "outflow")
    classgrid_align_words: tuple[str, ...] = ("resample", "resampled", "align", "aligned", "alignment", "reproject", "reprojected", "reprojection", "warp", "warped", "warping", "regrid", "regridded", "regridding", "snap", "snapped", "snapping", "coregister", "coregistered")
    classgrid_grid_compat_words: tuple[str, ...] = ("same", "match", "matching", "compatible", "compatibility", "exact", "need", "requires", "before", "first", "compare", "comparison", "pixel", "pixels", "origin", "spacing")
    classgrid_crop_words: tuple[str, ...] = ("rectangle", "rectangular", "bounding", "box", "window", "unmasked", "cutout", "frame", "clipped", "clip", "every", "whole")
    classgrid_admin_prefixes: tuple[str, ...] = ("city", "municipality", "district", "town", "region", "province", "metropolitan", "ward", "borough", "parish", "zone")
    classgrid_broad_veg_words: tuple[str, ...] = ("vegetation", "vegetated", "vegetative", "green", "greenery", "foliage", "plant", "plants", "flora", "canopy", "biomass")
    classgrid_veg_words: tuple[str, ...] = ("tree", "shrub", "grass", "forest", "wood", "woodland", "marsh", "swamp", "bog", "heath", "meadow", "pasture", "savanna", "mangrove", "bush", "scrub", "fern", "reed", "peat", "foliage", "vegetation", "green", "plant")
    classgrid_non_veg_words: tuple[str, ...] = ("sparse", "built", "artificial", "impervious", "concrete", "quarry", "mine", "industrial", "commercial", "residential", "water", "lake", "river", "sea", "ocean", "pond", "reservoir", "snow", "ice", "glacier", "rock", "sand", "barren", "desert", "soil", "gravel", "unclassified", "unknown", "nodata", "cloud", "shadow")
    classgrid_crop_class_words: tuple[str, ...] = ("farm", "farmland", "agri", "agriculture", "agricultural", "arable", "cultivated", "cultivation", "tillage", "orchard", "vineyard", "cropland")
    classgrid_water_words: tuple[str, ...] = ("water", "lake", "lakes", "river", "rivers", "sea", "ocean", "pond", "ponds", "reservoir", "lagoon", "estuary")
    classgrid_unavail_pop_words: tuple[str, ...] = ("resident", "residents", "inhabitant", "inhabitants", "capita", "people", "persons", "citizen", "household", "households", "demographic")
    classgrid_unavail_net_words: tuple[str, ...] = ("walking", "pedestrian", "footpath", "sidewalk", "length", "network", "road", "street", "streets", "route", "routes", "path", "paths", "distance", "travel", "commute", "accessibility", "transit")
    classgrid_unavail_conf_words: tuple[str, ...] = ("confidence", "posterior", "uncertainty", "likelihood", "quality", "reliability", "certainty", "probabilities", "probabilistic", "accuracy")
    # Multi-feed GTFS extension (G3 Part B): separate flag so existing profile hashes stay unchanged when false.
    family_gtfs_multifeed: bool = False
    gtfs_multi_stop_words: tuple[str, ...] = ("stop", "stops", "stop_id")
    gtfs_multi_route_words: tuple[str, ...] = ("route", "routes", "route_id", "operator")
    gtfs_multi_count_words: tuple[str, ...] = ("many", "count", "different", "distinct", "additional", "complete", "enough", "concatenating", "all")
    gtfs_multi_fare_words: tuple[str, ...] = ("fare", "fares", "cost", "price", "free", "ticket")
    gtfs_multi_calendar_words: tuple[str, ...] = ("weekday", "tomorrow", "timetable", "timetables", "calendar")
    gtfs_multi_itinerary_words: tuple[str, ...] = ("connection", "earliest", "arrival", "arrive", "departure", "departures", "leave", "journey", "bus", "buses", "transfer")
    gtfs_multi_first_last_words: tuple[str, ...] = ("first", "last", "latest")
    # The relational SQLite store family (G4, 1.12.2026): schema-discovered relational/graph SQLite DBs with guides.
    family_relstore: bool = False
    relstore_max_db_bytes: int = 300000000
    relstore_max_rows: int = 500000
    relstore_max_doc_bytes: int = 500000
    relstore_max_tables: int = 32
    relstore_query_timeout_seconds: float = 15.0
    relstore_catalog_timeout_seconds: float = 120.0
    relstore_default_decimals: int = 2
    relstore_words: tuple[str, ...] = ()
    # The elevation family (lidar point clouds, aligned elevation rasters, polygon zones, metadata and cost tables).
    family_elevation: bool = False
    elevation_max_file_bytes: int = 268435456
    elevation_max_zones: int = 200
    elevation_max_cost_rows: int = 500
    elevation_max_doc_bytes: int = 1048576
    elevation_default_decimals: int = 2
    elevation_surface_tokens: tuple[str, ...] = ("surface", "dsm", "max", "upper", "top", "highest")
    elevation_terrain_tokens: tuple[str, ...] = ("terrain", "dtm", "dem", "min", "lower", "ground", "bare", "earth")
    elevation_point_class_words: tuple[str, ...] = (
        "class", "classification", "code", "labelled", "labeled", "withheld", "noise")
    elevation_grid_words: tuple[str, ...] = (
        "grid", "grids", "raster", "rasters", "cell", "pixel", "pixels", "difference")
    elevation_cloud_words: tuple[str, ...] = (
        "point", "points", "record", "records", "return", "returns", "density", "header", "cloud", "tile",
        "highest", "maximum", "elevation", "z")
    elevation_crs_words: tuple[str, ...] = (
        "coordinate", "coordinates", "crs", "datum", "reference", "unit", "units", "projected", "geographic",
        "projection", "epsg", "longitude", "latitude", "wkt", "pixel", "cell")
    elevation_date_words: tuple[str, ...] = ("date", "dates", "period", "timestamp")
    elevation_date_event_words: tuple[str, ...] = (
        "collected", "collection", "acquired", "acquisition", "captured", "capture", "flown", "flight",
        "published", "publication", "created", "creation", "survey", "campaign")
    elevation_diff_words: tuple[str, ...] = (
        "difference", "minus", "negative", "nodata", "zero", "threshold", "exceed", "hectare", "hectares",
        "both", "least")
    elevation_zone_words: tuple[str, ...] = (
        "area", "areas", "zones", "share", "percentage", "percent", "mean", "average", "maximum", "max", "p95",
        "admissible", "admissibility", "filter", "support", "hole", "holes", "excluded", "difference")
    elevation_compare_words: tuple[str, ...] = (
        "between", "compare", "higher", "highest", "either", "both", "overlap", "combined", "total", "share")
    elevation_budget_words: tuple[str, ...] = (
        "budget", "cost", "audit", "pair", "choose", "select", "maximise", "maximize", "spend", "price", "fee")
    elevation_last_return_words: tuple[str, ...] = ("last",)
    elevation_first_return_words: tuple[str, ...] = ("first",)
    elevation_exact_words: tuple[str, ...] = ("unrounded",)
    # The paged CityJSON building-catalog family (G3 Part A): off by default.
    family_pagedcat: bool = False
    pagedcat_max_file_bytes: int = 50000000
    pagedcat_max_features: int = 50000
    pagedcat_max_vertices: int = 500000
    pagedcat_default_decimals: int = 2
    pagedcat_volume_words: tuple[str, ...] = ("volume", "solid", "enclosed")
    pagedcat_roof_words: tuple[str, ...] = ("roof", "ridge")
    pagedcat_area_words: tuple[str, ...] = ("area", "surface")
    pagedcat_topdown_words: tuple[str, ...] = ("top-down", "projected", "horizontal", "footprint", "miss")
    pagedcat_attr_words: tuple[str, ...] = ("attribute", "published", "flat", "sloping", "sloped", "agree", "adding")
    pagedcat_pv_words: tuple[str, ...] = ("panel", "capacity", "kwp", "pv", "solar", "screen", "tilt", "orientation", "azimuth")
    pagedcat_energy_words: tuple[str, ...] = ("electricity", "generation", "kwh", "mwh", "yield", "annual", "energy")
    pagedcat_inventory_words: tuple[str, ...] = ("many", "count", "distinct", "different", "complete", "inventory", "downloaded")
    pagedcat_complete_words: tuple[str, ...] = ("complete", "entire", "full", "inventory")
    pagedcat_page_words: tuple[str, ...] = ("page", "pages", "counter", "counters", "catalog", "catalogue", "extract")
    pagedcat_building_words: tuple[str, ...] = ("building", "buildings", "property", "object", "objects")
    pagedcat_date_words: tuple[str, ...] = ("year", "built", "construction", "date", "dated", "registered")
    pagedcat_null_words: tuple[str, ...] = ("no", "null", "missing", "absent", "zero", "drop")
    pagedcat_yield_data_terms: tuple[str, ...] = ("irradiance", "ghi", "dni", "kwh", "mwh", "yield", "weather", "solar", "sunshine", "radiance", "insolation")
    # The articles family (1.12.2026, experiment): scientific articles supplied as PDF or HTML. Its flag, its limits and
    # its word lists (general words only); see settings.toml.
    family_articles: bool = False
    articles_max_bytes: int = 67108864
    articles_max_pages: int = 300
    articles_max_text_chars: int = 3000000
    articles_cells_chars: int = 900
    articles_passage_sentences: int = 8
    articles_consistent_max_count: int = 2000
    articles_consistent_max_percents: int = 3
    articles_wholes_max: int = 12
    articles_consistent_show: int = 3
    articles_min_whole: int = 10
    articles_year_first: int = 1900
    articles_year_last: int = 2100
    articles_threshold_gap: int = 3
    articles_quote_words: int = 8
    articles_pair_facts: int = 2
    articles_row_min_chars: int = 3
    articles_max_number_chars: int = 40
    articles_max_token_chars: int = 64
    articles_passage_min_integer: int = 10
    articles_max_quantities: int = 12
    articles_max_sentence_chars: int = 20000
    articles_stop_words: tuple[str, ...] = ("a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by",
        "with", "and", "or", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
        "what", "which", "who", "whom", "how", "when", "where", "why", "do", "does", "did", "there", "than", "as",
        "per", "each", "any", "all", "can", "could", "would", "should", "will", "has", "have", "had", "if", "then",
        "so", "into", "about", "between", "according", "paper", "article", "study", "report", "reported", "give",
        "given", "tell", "list")
    articles_units: tuple[str, ...] = ("minutes", "minute", "min", "hours", "hour", "seconds", "days", "weeks",
        "months", "years", "m", "cm", "mm", "km", "km2", "m2", "ha", "hectares", "kg", "tonnes", "million",
        "thousand", "people", "persons", "residents", "percent", "metres", "metre", "meters", "meter", "centimetres",
        "centimeters", "kilometres", "kilometers")
    articles_percent_words: tuple[str, ...] = ("percent",)
    articles_complement_words: tuple[str, ...] = ("outside", "complement", "minus")
    articles_order_words: tuple[str, ...] = ("order", "rank", "ranked")
    articles_order_high_words: tuple[str, ...] = ("highest", "higher", "most", "largest", "longest", "descending")
    articles_order_low_words: tuple[str, ...] = ("lowest", "least", "smallest", "fewest", "lower", "ascending",
        "shortest")
    articles_threshold_min_words: tuple[str, ...] = ("at least", "no less than", "not less than", "a minimum of",
        "minimum of", "no fewer than", "not fewer than", "greater than or equal to", ">=", "≥")
    articles_threshold_max_words: tuple[str, ...] = ("at most", "no more than", "not more than", "a maximum of",
        "maximum of", "up to", "no greater than", "within", "not exceed", "less than or equal to", "<=", "≤")
    articles_threshold_lt_words: tuple[str, ...] = ("less than", "fewer than", "under", "below", "shorter than",
        "lower than", "smaller than", "<")
    articles_threshold_gt_words: tuple[str, ...] = ("more than", "greater than", "above", "over", "exceeds",
        "exceeding", ">")
    articles_row_skip_words: tuple[str, ...] = ("total", "all", "overall", "average", "mean", "median", "other",
        "others", "sum", "subtotal", "rest", "remaining", "yes", "no", "none", "n")
    articles_minus_words: tuple[str, ...] = ("minus",)
    articles_end_headings: tuple[str, ...] = ("references", "reference list", "bibliography", "literature cited",
        "works cited")
    articles_number_words: tuple[str, ...] = ("one=1", "two=2", "three=3", "four=4", "five=5", "six=6", "seven=7",
        "eight=8", "nine=9", "ten=10", "eleven=11", "twelve=12")
    articles_quantity_words: tuple[str, ...] = ("how many", "how much", "what share", "what percentage",
        "percentage", "figures", "count", "number of", "period", "when", "how long")
    articles_unit_aliases: tuple[str, ...] = ("metres=m", "metre=m", "meters=m", "meter=m", "centimetres=cm",
        "centimetre=cm", "centimeters=cm", "centimeter=cm", "kilometres=km", "kilometre=km", "kilometers=km",
        "kilometer=km", "min=minutes", "minute=minutes", "hour=hours", "second=seconds", "day=days")
    articles_question_weight: float = 0.3
    articles_digit_boost: float = 1.0
    articles_pair_gap: int = 8
    articles_passage_join: int = 2
    articles_join_chars: int = 600
    articles_min_words: int = 6
    articles_bm25_b: float = 0.3
    articles_date_boost: float = 1.0
    articles_date_words: tuple[str, ...] = ("when", "period", "date", "year", "month", "conducted", "took place",
        "held", "during")
    articles_month_words: tuple[str, ...] = ("january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december", "sept")
    articles_caption_words: tuple[str, ...] = ("table", "tables", "figure", "figures", "fig", "supplementary")
    articles_wholes_many: int = 6
    articles_author_chars: int = 1500
    articles_consistent_words: tuple[str, ...] = ("consistent", "fit", "fits", "match", "matches")
    articles_normative_words: tuple[str, ...] = ("must", "should", "shall", "required", "need to", "has to")
    articles_share_words: tuple[str, ...] = ("percent", "percentage", "per cent", "proportion", "share", "fraction")
    articles_label_words: tuple[str, ...] = ("table", "tables", "figure", "figures", "fig", "page", "pages",
        "section", "appendix", "supplement", "equation", "step", "version", "scenario", "case", "group", "model",
        "phase", "wave", "round", "trial", "stage", "level", "type", "class")


# The settings of the GTFS family start with this, the generic ones of the families with FAMILY_PREFIX, and the flag of
# each family (on = the family may answer) is in FAMILY_FLAGS.
GTFS_PREFIX = "gtfs_"
GTFS_MULTI_PREFIX = "gtfs_multi_"
LINKED_PREFIX = "linked_"
IFC_PREFIX = "ifc_"
INVENTORY_PREFIX = "inventory_"
FAMILY_PREFIX = "family_"
CODETABLES_PREFIX = "codetables_"
TABLES_PREFIX = "tables_"
GEOREG_PREFIX = "georeg_"
PAGEDCAT_PREFIX = "pagedcat_"
SERIES_PREFIX = "series_"
SNAPSHOTS_PREFIX = "snapshots_"
CLASSGRID_PREFIX = "classgrid_"
RELSTORE_PREFIX = "relstore_"
ELEVATION_PREFIX = "elevation_"
ARTICLES_PREFIX = "articles_"
# The settings of the audit notes of the SQL agent; with the flag off they are not part of the run hash.
AUDIT_NOTES_PREFIX = "sql_audit_notes"
# The flag of each family (provider) and the prefix of its own settings: with the flag off the flag and those
# settings are not part of the run hash, whatever the other families are.
TREES_PREFIX = "trees_"
GEOCAT_PREFIX = "geocat_"
# The prefix of the record family is its flag itself, so that with it off neither the flag nor its settings are
# in the hash.
PROVIDER_PREFIXES = {"family_gtfs": GTFS_PREFIX, "family_gtfs_multifeed": GTFS_MULTI_PREFIX,
                     "family_trees": TREES_PREFIX, "family_ifc": IFC_PREFIX,
                     "family_records": "family_records", "family_inventory": INVENTORY_PREFIX,
                     "family_linked": LINKED_PREFIX, "family_georeg": GEOREG_PREFIX,
                     "family_series": SERIES_PREFIX, "family_snapshots": SNAPSHOTS_PREFIX,
                     "family_geocat": GEOCAT_PREFIX,
                     "family_codetables": CODETABLES_PREFIX,
                     "family_designs": "designs_",
                     "family_classgrid": CLASSGRID_PREFIX,
                     "family_relstore": RELSTORE_PREFIX,
                     "family_elevation": ELEVATION_PREFIX,
                     "family_pagedcat": PAGEDCAT_PREFIX,
                     "family_articles": ARTICLES_PREFIX,
                     "family_tables": TABLES_PREFIX}
FAMILY_FLAGS = tuple(PROVIDER_PREFIXES)
# The kind of a setting that is not a whole number above 0.
_KINDS = {"format_retries": "count", "request_kinds": "kinds", "no_source_text": "text", "unanswered_text": "text",
          "agent": "bool", "sql_agent": "bool", "sql_think": "bool", "sql_think_first_turn_only": "bool",
          "sql_think_length_fallback": "bool", "sql_think_force_close": "bool",
          "sql_think_temperature": "nonneg_float", "sql_think_top_p": "ratio", "sql_think_top_k": "count",
          "sql_sample_rows": "count", "sql_distinct_max_cols": "count", "sql_wide_keep_head_cols": "count",
          "sql_wide_keep_tail_cols": "count", "sql_wide_keep_text_cols": "count", "sql_wkt_sniff_rows": "count",
          "sql_empty_hint_max_tables": "count", "sql_empty_hint_max_cols": "count",
          "sql_link_max_cands": "count", "sql_link_max_tables": "count", "sql_link_max_cols": "count",
          "sql_join_min_overlap": "ratio", "sql_rank_idf_smooth": "nonneg_float",
          "sql_schema_max_full_cols": "count", "sql_schema_max_tables_per_source": "count",
          "sql_rank_bm25_k1": "nonneg_float", "sql_rank_bm25_b": "ratio",
          "sql_rank_head_weight": "nonneg_float", "sql_rank_col_weight": "nonneg_float",
          "sql_rank_val_weight": "nonneg_float", "sql_rank_companion_weight": "nonneg_float",
          "sql_rank_hit_weight": "nonneg_float", "sql_rank_twin_diff_weight": "nonneg_float",
          "sql_twin_col_jaccard": "ratio", "sql_twin_tie_margin": "nonneg_float",
          "sql_companion_max_tokens": "count", "sql_companion_max_excerpts": "count",
          "sql_value_match_scan_max_cols": "count", "sql_value_match_max_cols": "count",
          "sql_multipart": "bool", "sql_multipart_synthesis_calls": "count",
          "sql_doc_passages": "bool",
          "sql_doc_max_passages": "count", "sql_doc_max_passages_per_source": "count",
          "sql_doc_max_tokens": "count",
          "sql_html_tables": "bool", "sql_gtfs_trips": "bool",
          "sql_pdf_tables": "bool", "pack_reject_bare_yes_no": "bool",
          "sql_rank_extra_weight": "nonneg_float",
          "sql_rank_meta_penalty": "ratio", "sql_schema_full_budget_share": "ratio",
          "sql_value_linking": "bool", "sql_compact_max_cols": "count", "sql_compact_title_chars": "count",
          "sql_index_max_cols": "count", "sql_index_large_max_cols": "count",
          "sql_key_exact_names": "text_list", "sql_key_suffixes": "text_list", "sql_key_prefixes": "text_list",
          "plan_think": "bool", "trace": "bool",
          "fallback_reserve_calls": "count", "fallback_reserve_tokens": "count", "answer_default_decimals": "count",
          "plan_revisions": "count", "answer_check": "bool", "answer_check_repairs": "count",
          "answer_check_soft": "bool", "sql_date_notes": "bool", "sql_source_ranking": "bool",
          "sql_source_rank_boost": "ratio", "sql_gtfs_feed_by_date": "bool", "sql_date_iso_columns": "bool",
          "question_values": "bool", "expected_answer_type": "bool", "sql_auto_repair": "bool",
          "sql_auto_repair_column_similarity": "ratio",
          "sql_auto_repair_wide_columns": "bool",
          "sql_auto_repair_wide_hint_max_columns": "count", "sql_empty_diagnose": "bool",
          "sql_empty_diagnose_max_values": "count",
          "sql_empty_diagnose_max_distinct": "count", "share_hundred_hint": "bool",
          "share_hundred_column_words": "text_list",
          "answer_check_number_from_sql": "bool", "answer_check_gave_up_with_rows": "bool",
          "answer_check_give_up_phrases": "text_list", "answer_check_question_types": "bool",
          "expected_answer_parts": "bool", "answer_check_share_extreme": "bool",
          "answer_check_share_words": "text_list", "answer_check_share_unbounded_words": "text_list",
          "expected_answer_part_words": "text_list", "sql_understand": "bool",
          "sql_share_denominator_fix": "bool",
          "understand_lexicon": "path", "understand_mode": "enum",
          "understand_subphase_retries": "count", "understand_sub_early_call_limit": "count",
          "understand_fallback": "enum", "sql_program_periods": "bool",
          "sql_long_tables": "bool", "sql_long_table_views": "bool",
          "sql_long_view_max_rows": "count", "sql_long_max_wide_cols": "count", "sql_long_max_eav_cols": "count",
          "sql_long_year_min_ratio": "nonneg_float", "sql_long_year_min_distinct": "ratio",
          "sql_long_eav_min_ratio": "nonneg_float", "sql_long_eav_min_distinct": "ratio",
          "sql_long_eav_min_avg_keys": "nonneg_float", "sql_long_eav_min_grid_fill": "ratio",
          "sql_long_eav_min_repeat_share": "ratio",
          "sql_spatial_functions": "bool", "sql_spatial_cache_max_vertices": "count",
          "sql_spatial_geodesic_fine_pairs": "count", "sql_spatial_bare_proj_min_coord": "nonneg_float",
          "sql_gtfs_indexes": "bool", "sql_shape_notes": "bool", "sql_audit_notes": "bool",
          "sql_audit_notes_max_seconds": "nonneg_float",
          "sql_shape_notes_max_chars": "count", "sql_shape_notes_max_tokens": "count",
          "sql_shape_notes_total_tol": "ratio", "sql_shape_notes_total_col_min_share": "ratio",
          "sql_shape_notes_text_num_min_share": "ratio", "sql_shape_notes_text_clean_min_share": "ratio",
          "sql_shape_notes_active_null_min_share": "ratio", "sql_shape_notes_m2o_max_distinct_share": "ratio",
          "sql_plan_execute": "bool", "sql_plan_answer_only": "bool", "sql_program_parts": "bool",
          "program_parts_requests": "text_list", "program_parts_name_requests": "text_list",
          "program_parts_references": "text_list", "program_parts_possessives": "text_list",
          "program_parts_plural": "text_list",
          "program_parts_percent_words": "text_list", "program_parts_conditions": "text_list",
          "program_parts_mode_words": "text_list", "program_parts_determiners": "text_list",
          "program_parts_respectively": "text_list", "program_parts_min_words": "text_list",
          "program_parts_and_prepositions": "text_list", "program_parts_measure_questions": "text_list",
          "program_parts_comma_do": "text_list", "program_parts_comma_noun": "text_list",
          "program_parts_points_words": "text_list",
          "program_parts_both_words": "text_list", "program_parts_each_words": "text_list",
          "program_parts_comparison_words": "text_list", "program_parts_scope_stop_words": "text_list",
          "program_parts_imperatives": "text_list", "program_parts_entity_words": "text_list",
          "program_parts_value_entity_words": "text_list", "program_parts_amount_words": "text_list",
          "program_parts_do_words": "text_list",
          "check_format_words": "text_list",
          "check_time_units": "text_list",
          "check_state_verbs": "text_list",
          "check_count_words": "text_list",
          "check_decimal_words": "text_list",
          "check_whole_words": "text_list",
          "check_whole_units": "text_list",
          "check_to_words": "text_list",
          "sql_choose_links": "bool", "choose_links_jokers": "count", "choose_links_allow_unshared": "bool",
          "choose_links_date_words": "text_list",
          "family_gtfs": "bool", "family_series": "bool", "family_trees": "bool", "family_georeg": "bool", "family_snapshots": "bool", "family_geocat": "bool", "family_tables": "bool", "family_program_answer": "bool", "tables_requests": "bool",
          "tables_text_sources_only": "bool", "tables_typed": "bool", "tables_part_facts": "count", "tables_program_answer": "bool",
          "tables_program_answer_docs": "bool", "tables_answer_facts": "count", "tables_small_sample": "count",
          "tables_min_documented_share": "ratio", "tables_min_rows": "count", "tables_require_part_facts": "bool",
          "tables_request_retry": "bool", "gtfs_pick": "bool", "family_think": "bool", "gtfs_exception_dates_max": "count",
          "gtfs_id_words": "text_list", "gtfs_words_entrance": "text_list", "gtfs_words_platform": "text_list",
          "gtfs_words_boarding_area": "text_list", "gtfs_words_generic_node": "text_list",
          "gtfs_words_station": "text_list", "gtfs_units_m": "text_list", "gtfs_units_km": "text_list",
          "gtfs_units_seconds": "text_list", "gtfs_units_minutes": "text_list", "gtfs_buffer_words": "text_list",
          "gtfs_depart_words": "text_list", "gtfs_named_day_words": "text_list", "gtfs_mode_words": "text_list",
          "family_linked": "bool", "family_designs": "bool", "linked_ask": "bool",
          "linked_short_sentences": "bool",
          "gtfs_feed_words": "text_list", "gtfs_menu_noise_words": "text_list",
          "gtfs_path_words": "text_list", "gtfs_distance_words": "text_list", "gtfs_transfer_words": "text_list",
          "gtfs_duration_words": "text_list", "gtfs_compare_words": "text_list",
          "gtfs_role_words": "text_list", "gtfs_bike_words": "text_list", "gtfs_wheelchair_words": "text_list",
          "gtfs_flag_words": "text_list", "gtfs_clock_words": "text_list",
          "gtfs_model_words": "text_list",
          "gtfs_permit_words": "text_list",
          "gtfs_exclude_words": "text_list",
          "gtfs_remove_words": "text_list",
          "gtfs_all_modes_words": "text_list",
          "gtfs_unrestricted_words": "text_list",
          "gtfs_default_words": "text_list",
          "gtfs_mode_names": "text_list",
          "gtfs_link_words": "text_list",
          "gtfs_centre_words": "text_list",
          "gtfs_within_words": "text_list",
          "gtfs_return_words": "text_list",
          "gtfs_which_words": "text_list",
          "gtfs_via_words": "text_list",
          "gtfs_via_end_words": "text_list",
          "gtfs_rank_max_routes": "count", "gtfs_holidays": "text_list", "gtfs_utc_words": "text_list", "gtfs_local_words": "text_list", "gtfs_file_words": "text_list", "gtfs_pronoun_words": "text_list",
          "gtfs_all_children_words": "text_list", "gtfs_active_words": "text_list", "gtfs_calendar_words": "text_list", "gtfs_label_noise_words": "text_list",
          "family_codetables": "bool", "codetables_fallback_encodings": "text_list", "codetables_coordinate_words": "text_list",
          "codetables_coordinate_pairs": "text_list", "codetables_file_words": "text_list", "codetables_code_marks": "text_list", "codetables_code_joins": "text_list",
          "codetables_join_noise_words": "text_list", "codetables_scope_labels": "text_list",
          "codetables_format_words": "text_list", "codetables_values_words": "text_list", "codetables_keys_words": "text_list",
          "codetables_pairs_words": "text_list", "codetables_codes_words": "text_list",
          "codetables_define_words": "text_list", "codetables_join_min_share": "ratio", "codetables_counts_words": "text_list",
          "codetables_quantity_words": "text_list", "codetables_link_words": "text_list", "codetables_decline_words": "text_list",
          "family_gtfs_multifeed": "bool",
          "gtfs_multi_stop_words": "text_list", "gtfs_multi_route_words": "text_list",
          "gtfs_multi_count_words": "text_list", "gtfs_multi_fare_words": "text_list",
          "gtfs_multi_calendar_words": "text_list", "gtfs_multi_itinerary_words": "text_list",
          "gtfs_multi_first_last_words": "text_list",
          "family_label_inline_chars": "count", "family_stop_words": "text_list",
          "family_abbreviations": "text_list", "family_no_facts_note": "text",
          "family_kinds_call_when_sure": "bool", "family_value_guard": "bool", "family_value_guard_top": "bool",
          "family_value_guard_mode": "enum", "family_value_guard_need": "enum", "family_answer_mode": "enum", "family_answer_program_providers": "text_list", "family_select_model_first": "bool", "family_program_max_chars": "count", "family_program_cut_words": "text_list", "family_program_sure_only": "bool", "family_value_guard_skip_numbered": "bool", "family_short_answer": "bool", "family_short_note": "text", "family_yes_no_first": "bool", "family_yes_no_words": "text_list", "family_yes_no_note": "text",
          "family_short_max_chars": "count", "family_irregular_plurals": "text_list", "family_no_facts_answer": "text",
          "family_inventory": "bool", "inventory_key_words": "text_list", "inventory_negation_words": "text_list",
          "inventory_positive_words": "text_list", "inventory_zero_words": "text_list",
          "inventory_max_words": "text_list", "inventory_min_words": "text_list",
          "inventory_blank_words": "text_list", "inventory_auxiliary_words": "text_list", "inventory_mean_words": "text_list",
          "inventory_count_words": "text_list", "inventory_remove_words": "text_list",
          "inventory_coordinate_words": "text_list", "inventory_notes": "text",
          "inventory_blank_strip_chars": "chars", "inventory_code_words": "text_list",
          "family_records": "bool", "family_records_words": "text_list",
          "family_records_prefix_links": "text_list", "family_records_rule_words": "text_list",
          "family_records_rule_operators": "text_list", "family_records_rule_negations": "text_list",
          "family_records_number_links": "text_list", "family_records_docs_anchor_weights": "text_list",
          "family_records_accept_guide_parts": "bool", "family_records_yes_no_words": "text_list",
          "family_records_measure_words": "text_list", "family_records_compare_symbols": "text_list",
          "family_articles": "bool",
          "articles_max_bytes": "int",
          "articles_max_pages": "int",
          "articles_max_text_chars": "int",
          "articles_cells_chars": "int",
          "articles_passage_sentences": "int",
          "articles_consistent_max_count": "int",
          "articles_consistent_max_percents": "int",
          "articles_wholes_max": "int",
          "articles_consistent_show": "int",
          "articles_min_whole": "int",
          "articles_year_first": "int",
          "articles_year_last": "int",
          "articles_threshold_gap": "int",
          "articles_quote_words": "int",
          "articles_pair_facts": "int",
          "articles_row_min_chars": "int",
          "articles_max_number_chars": "int",
          "articles_max_token_chars": "int",
          "articles_passage_min_integer": "int",
          "articles_max_quantities": "int",
          "articles_max_sentence_chars": "int",
          "articles_stop_words": "text_list",
          "articles_units": "text_list",
          "articles_percent_words": "text_list",
          "articles_complement_words": "text_list",
          "articles_order_words": "text_list",
          "articles_order_high_words": "text_list",
          "articles_order_low_words": "text_list",
          "articles_threshold_min_words": "text_list",
          "articles_threshold_max_words": "text_list",
          "articles_threshold_lt_words": "text_list",
          "articles_threshold_gt_words": "text_list",
          "articles_row_skip_words": "text_list",
          "articles_label_words": "text_list",
          "articles_question_weight": "nonneg_float", "articles_digit_boost": "nonneg_float",
          "articles_pair_gap": "int",
          "articles_minus_words": "text_list",
          "articles_share_words": "text_list",
          "articles_wholes_many": "int",
          "articles_author_chars": "int",
          "articles_consistent_words": "text_list",
          "articles_normative_words": "text_list",
          "articles_passage_join": "int",
          "articles_join_chars": "int",
          "articles_min_words": "int",
          "articles_bm25_b": "ratio",
          "articles_date_boost": "nonneg_float",
          "articles_date_words": "text_list",
          "articles_month_words": "text_list",
          "articles_caption_words": "text_list",
          "articles_unit_aliases": "text_list",
          "articles_quantity_words": "text_list",
          "articles_number_words": "text_list",
          "articles_end_headings": "text_list",
          "family_ifc": "bool", "ifc_space_words": "text_list", "ifc_flat_words": "text_list",
          "ifc_area_words": "text_list", "ifc_comma_words": "text_list", "ifc_point_words": "text_list",
          "ifc_rate_words": "text_list", "ifc_area_unit_words": "text_list",
          "ifc_budget_words": "text_list",
          "ifc_geometry_words": "text_list", "ifc_distance_words": "text_list", "ifc_height_words": "text_list",
          "ifc_sum_words": "text_list", "ifc_count_words": "text_list", "ifc_flag_words": "text_list",
          "ifc_workbook_words": "text_list", "ifc_energy_words": "text_list", "ifc_file_words": "text_list",
          "ifc_unset_values": "text_list", "ifc_energy_terms": "text_list",
          "ifc_name_separators": "text_list", "ifc_placeholder_values": "text_list",
          "ifc_example_headers": "text_list", "ifc_pset_headers": "text_list", "ifc_ref_headers": "text_list",
          "ifc_type_headers": "text_list", "ifc_quantity_option_words": "text_list",
          "ifc_book_unreadable_note": "text",
          "family_classgrid": "bool",
          "classgrid_area_words": "text_list", "classgrid_share_words": "text_list",
          "classgrid_count_words": "text_list", "classgrid_coverage_words": "text_list",
          "classgrid_change_words": "text_list", "classgrid_transition_words": "text_list",
          "classgrid_meta_build_words": "text_list", "classgrid_meta_date_words": "text_list",
          "classgrid_std_datetime_keys": "text_list",
          "classgrid_scope_words": "text_list", "classgrid_exclude_words": "text_list",
          "classgrid_include_words": "text_list", "classgrid_compare_words": "text_list",
          "classgrid_direction_words": "text_list", "classgrid_gain_words": "text_list",
          "classgrid_loss_words": "text_list", "classgrid_align_words": "text_list",
          "classgrid_grid_compat_words": "text_list",
          "classgrid_crop_words": "text_list", "classgrid_admin_prefixes": "text_list",
          "classgrid_broad_veg_words": "text_list", "classgrid_veg_words": "text_list",
          "classgrid_non_veg_words": "text_list", "classgrid_crop_class_words": "text_list",
          "classgrid_water_words": "text_list", "classgrid_unavail_pop_words": "text_list",
          "classgrid_unavail_net_words": "text_list", "classgrid_unavail_conf_words": "text_list",
          "family_relstore": "bool", "relstore_query_timeout_seconds": "nonneg_float",
          "relstore_catalog_timeout_seconds": "nonneg_float",
          "relstore_default_decimals": "count", "relstore_words": "text_list",
          "family_elevation": "bool", "elevation_default_decimals": "count",
          "elevation_surface_tokens": "text_list", "elevation_terrain_tokens": "text_list",
          "elevation_point_class_words": "text_list", "elevation_grid_words": "text_list",
          "elevation_cloud_words": "text_list", "elevation_crs_words": "text_list",
          "elevation_date_words": "text_list", "elevation_date_event_words": "text_list",
          "elevation_diff_words": "text_list",
          "elevation_zone_words": "text_list", "elevation_compare_words": "text_list",
          "elevation_budget_words": "text_list", "elevation_last_return_words": "text_list",
          "elevation_first_return_words": "text_list", "elevation_exact_words": "text_list",
          "family_pagedcat": "bool", "pagedcat_default_decimals": "count",
          "pagedcat_volume_words": "text_list", "pagedcat_roof_words": "text_list",
          "pagedcat_area_words": "text_list", "pagedcat_topdown_words": "text_list",
          "pagedcat_attr_words": "text_list", "pagedcat_pv_words": "text_list",
          "pagedcat_energy_words": "text_list", "pagedcat_inventory_words": "text_list",
          "pagedcat_complete_words": "text_list", "pagedcat_page_words": "text_list",
          "pagedcat_building_words": "text_list", "pagedcat_date_words": "text_list",
          "pagedcat_null_words": "text_list", "pagedcat_yield_data_terms": "text_list"}
# Caps that no local value may raise: the challenge rules per question.
_CAPS = {"max_calls_per_question": MAX_CALLS, "select_max_tokens": MAX_GENERATED_TOKENS,
         "plan_max_tokens": MAX_GENERATED_TOKENS, "fallback_reserve_tokens": MAX_GENERATED_TOKENS,
         "plan_think_max_tokens": MAX_GENERATED_TOKENS, "sql_max_tokens": MAX_GENERATED_TOKENS,
         "sql_think_max_tokens": MAX_GENERATED_TOKENS, "understand_max_tokens": MAX_GENERATED_TOKENS,
         "understand_subphase_max_tokens": MAX_GENERATED_TOKENS, "understand_p3_max_tokens": MAX_GENERATED_TOKENS,
         "understand_p4_max_tokens": MAX_GENERATED_TOKENS, "understand_p5_max_tokens": MAX_GENERATED_TOKENS,
         "program_parts_max_tokens": MAX_GENERATED_TOKENS,
         "choose_links_p5_max_tokens": MAX_GENERATED_TOKENS, "choose_links_p6_max_tokens": MAX_GENERATED_TOKENS,
         "program_periods_max_tokens": MAX_GENERATED_TOKENS, "gtfs_pick_max_tokens": MAX_GENERATED_TOKENS,
         "tables_request_max_tokens": MAX_GENERATED_TOKENS, "family_answer_max_tokens": MAX_GENERATED_TOKENS,
         "family_part_max_tokens": MAX_GENERATED_TOKENS, "family_kinds_max_tokens": MAX_GENERATED_TOKENS,
         "linked_ask_max_tokens": MAX_GENERATED_TOKENS}
# A phase of the staged answer takes one to three calls (package D, 25.11.2026); subphases at most 5 (D1-P).
_SQL_MAX = {"sql_max_attach_sources": 9, "answer_check_repairs": 2, "understand_max_attempts": 3,
            "understand_subphase_max_calls": 5, "understand_subphase_retries": 2, "understand_p3_max_parts": 10,
            "understand_quote_max_chars": 500, "understand_sub_early_call_limit": 5,
            "understand_sub_max_tables": 20, "understand_sub_max_cols": 200, "understand_max_decimals": 12,
            "sql_long_max_keys": 64,
            "sql_long_max_wide_cols": 256, "sql_long_max_eav_cols": 256, "sql_long_max_ent_cands": 64,
            "sql_spatial_max_seg_ops": 5000000, "sql_spatial_cache_max_vertices": 10000000,
            "sql_spatial_geodesic_fine_pairs": 1000000,
            "sql_shape_notes_max_chars": 8000, "sql_shape_notes_max_lines": 64,
            "sql_shape_notes_max_tokens": 2000, "sql_shape_notes_sample_rows": 20000,
            "sql_shape_notes_max_tables": 24, "sql_shape_notes_max_code_values": 32,
            "sql_shape_notes_vm_steps": 250000000, "sql_shape_notes_total_vm_steps": 1000000000,
            "sql_shape_notes_max_queries": 500,
            "sql_shape_notes_probe_rows": 500000, "sql_shape_notes_total_max_group_rows": 5000,
            "sql_plan_max_parts": 16, "program_parts_attempts": 2, "program_parts_max_candidates": 3,
            "choose_links_top_tables": 10, "choose_links_table_cols": 30,
            "choose_links_max_columns": 10, "choose_links_max_values": 10, "choose_links_samples": 5,
            "choose_links_attempts": 2, "choose_links_jokers": 1, "choose_links_view_rows": 5000,
            "program_periods_attempts": 2, "family_max_calls": 7, "linked_ask_attempts": 3,
            "linked_max_requests": 8}
_SQL_MIN = {"sql_max_value_bytes": 1024, "sql_shape_notes_max_code_values": 2,
            "sql_shape_notes_vm_steps": 1000, "sql_shape_notes_total_vm_steps": 1000,
            "sql_shape_notes_probe_rows": 100,
            "sql_shape_notes_total_max_group_rows": 3}


@dataclass(frozen=True)
class RunSettings:
    """Every section of settings a run uses."""
    model: ModelSettings
    answering: AnsweringSettings
    packing: PackingSettings
    retrieval: RetrievalSettings
    readers: ReaderSettings
    tools: ToolSettings
    # The image descriptions (round 013, 23.11.2026).
    vision: VisionSettings

    def prompt_hashes(self, hashes: Mapping[str, str]) -> dict[str, str]:
        """The SHA256 of the prompts this run can use: only the active route's agent prompts are included, and the
        answer check's only when it is on (package A, 25.11.2026), and the understanding phase's, with the SHA256 of
        its lexicon, only when it can run (package D1, 25.11.2026), and the pick of the program's periods only with it
        and sql_program_periods (exp/p4, 29.11.2026)."""
        if not self.answering.agent:
            exclude = set(AGENT_PROMPTS) | set(SQL_PROMPTS)
        elif self.answering.sql_agent:
            exclude = set(AGENT_PROMPTS)
        else:
            exclude = set(SQL_PROMPTS)
        if not self.answering.answer_check:
            exclude.add(ANSWER_CHECK_PROMPT)
        if not understanding_runs(self.answering):
            exclude.update(UNDERSTAND_PROMPTS)
            exclude.update(UNDERSTAND_SUBPHASE_PROMPTS)
        elif self.answering.understand_mode != "subphases":
            exclude.update(UNDERSTAND_SUBPHASE_PROMPTS)
        elif self.answering.understand_fallback == "none":
            exclude.update(UNDERSTAND_PROMPTS)
        if not program_parts_run(self.answering):
            exclude.update(PROGRAM_PARTS_PROMPTS)
        # Phases 5 and 6 (29.11.2026) only when they can run: after a reading of the understanding phase.
        if not (understanding_runs(self.answering) and self.answering.sql_choose_links):
            exclude.update(CHOOSE_LINKS_PROMPTS)
        # The pick of the program's periods only when it can run (exp/p4, 29.11.2026).
        if not (understanding_runs(self.answering) and self.answering.sql_program_periods):
            exclude.update(PERIOD_PROMPTS)
        # The prompts of the families only with a family on (30.11.2026), those of the GTFS family with its flag.
        if not families_on(self.answering):
            exclude.update(FAMILY_PROMPTS)
        if not self.answering.family_gtfs:
            exclude.update(GTFS_PROMPTS)
        if not self.answering.family_tables:
            exclude.update(TABLES_PROMPTS)
        if not (self.answering.family_linked and self.answering.linked_ask):
            # LINKED_PROMPTS is written beside this (linked ask); read by name so that this works before it lands.
            exclude.update(getattr(prompts_module, "LINKED_PROMPTS", ()))
        found = {name: value for name, value in hashes.items() if name not in exclude}
        if understanding_runs(self.answering):
            found[LEXICON_HASH] = lexicon_sha256(lexicon_path(self.answering.understand_lexicon))
        return found

    def run_hash(self, prompt_hashes: Mapping[str, str]) -> str:
        """The settings hash of the run log, over every section and the SHA256 of each prompt file the run can use: a
        resume with other settings or other prompts is refused (the owner's decision of 16.11.2026)."""
        answering = asdict(self.answering)
        if not self.answering.sql_audit_notes:
            # Off, the audit notes are not part of the hash: the run is the one without them.
            answering = {name: value for name, value in answering.items()
                         if not name.startswith(AUDIT_NOTES_PREFIX)}
        # The flag and the settings of a provider whose flag is off are not part of the hash, so a run with only
        # another family on keeps its hash; with every family off the generic ones are not either: the run is the
        # one without them.
        off_flags = {flag for flag in PROVIDER_PREFIXES if not getattr(self.answering, flag, False)}
        off = tuple(f"{flag}_" for flag in off_flags)
        off += tuple(PROVIDER_PREFIXES[flag] for flag in off_flags)
        if not families_on(self.answering):
            off += (FAMILY_PREFIX,)
        answering = {name: value for name, value in answering.items()
                     if not name.startswith(off) and name not in off_flags}
        if not self.answering.family_program_answer:
            # Off, the hook of the program answer is not part of the hash: the run is the one without it.
            answering = {name: value for name, value in answering.items() if name != "family_program_answer"}
        if self.answering.family_value_guard_need == "any":
            # The default is not part of the hash: the run is the one before the setting existed.
            answering = {name: value for name, value in answering.items()
                         if name not in ("family_value_guard_need",)}
        if self.answering.family_answer_mode == "model":
            # The default is not part of the hash: the run is the one before the mode existed (the list too, which
            # counts only in "program" mode and only while it is not empty).
            answering = {name: value for name, value in answering.items()
                         if name not in ("family_answer_mode", "family_answer_program_providers")}
        elif not self.answering.family_answer_program_providers:
            answering = {name: value for name, value in answering.items()
                         if name != "family_answer_program_providers"}
        if not self.answering.family_select_model_first:
            # False, the order of the kinds is not part of the hash: the run is the one before it existed.
            answering = {name: value for name, value in answering.items() if name != "family_select_model_first"}
        if not self.answering.family_program_max_chars:
            # 0, the limit of a program answer is not part of the hash: the run is the one before it existed.
            answering = {name: value for name, value in answering.items() if name != "family_program_max_chars"}
        if not self.answering.family_program_cut_words:
            # Empty, the cut words of a program answer are not part of the hash: the run is the one before them.
            answering = {name: value for name, value in answering.items() if name != "family_program_cut_words"}
        if not self.answering.family_program_sure_only:
            # False, the sure-kinds rule of the program answer is not part of the hash: the run is the one before it.
            answering = {name: value for name, value in answering.items() if name != "family_program_sure_only"}
        if not self.answering.family_value_guard_skip_numbered:
            # False, the rule is not part of the hash: the run is the one before it existed.
            answering = {name: value for name, value in answering.items()
                         if name != "family_value_guard_skip_numbered"}
        if not self.answering.family_short_answer:
            # Off, the short form is not part of the hash: the run is the one before it existed.
            answering = {name: value for name, value in answering.items()
                         if name not in ("family_short_answer", "family_short_note", "family_short_max_chars")}
        if not self.answering.linked_short_sentences:
            # Off, the short sentences of the linked family are not part of the hash: the run is the one before them.
            answering = {name: value for name, value in answering.items()
                         if name not in ("linked_short_sentences", "linked_sentence_max_chars")}
        if not self.answering.family_yes_no_first:
            # Off, the yes/no note is not part of the hash: the run is the one before it existed.
            answering = {name: value for name, value in answering.items()
                         if name not in ("family_yes_no_first", "family_yes_no_words", "family_yes_no_note")}
        return settings_hash({"model": self.model, "answering": answering, "packing": self.packing,
                              "retrieval": self.retrieval, "readers": self.readers, "tools": self.tools,
                              "prompts": self.prompt_hashes(prompt_hashes), "vision": self.vision})

    @property
    def max_calls(self) -> int:
        """The calls of one question: the smaller of the two limits."""
        return min(self.answering.max_calls_per_question, self.model.max_calls)

    @property
    def question_max_calls(self) -> int:
        """The most calls one question may take with its descriptions: the answering calls and those vision may add,
        within the model's limit (decision Z5 of 23.11.2026); the answering calls alone without vision."""
        if not self.vision.enabled:
            return self.max_calls
        return min(self.model.max_calls, self.max_calls + self.vision.max_calls_per_question)


def load_answering_settings(config_file: Path | None = None) -> AnsweringSettings:
    """The defaults of settings.toml, with `[answering]` of `config_file` over them when that file exists."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _ANSWERING, Path(SETTINGS_FILE))
    overrides = (_table(_read_config(config_file), _ANSWERING, config_file)
                 if config_file is not None and config_file.is_file() else {})
    unknown = sorted(set(overrides) - {item.name for item in fields(AnsweringSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown answering setting(s) {', '.join(unknown)} in [{_ANSWERING}].")
    values = defaults | overrides
    settings = AnsweringSettings(**{item.name: _checked(item.name, values[item.name])
                                    for item in fields(AnsweringSettings)})
    # Only the agent spends the calls before the reserve; without it any number of calls is a valid run.
    if settings.agent and settings.fallback_reserve_calls >= settings.max_calls_per_question:
        raise ConfigError(f"[{_ANSWERING}] fallback_reserve_calls must be below max_calls_per_question "
                          f"({settings.max_calls_per_question}), not {settings.fallback_reserve_calls}: the agent "
                          f"needs a call of its own.")
    if settings.program_periods_min_year > settings.program_periods_max_year:
        raise ConfigError(f"[{_ANSWERING}] program_periods_min_year ({settings.program_periods_min_year}) may not be "
                          f"after program_periods_max_year ({settings.program_periods_max_year}).")
    if settings.sql_plan_execute and not understanding_runs(settings):
        raise ConfigError(
            f"[{_ANSWERING}] sql_plan_execute requires sql_understand = true (with agent and sql_agent on)."
        )
    # The lexicon of the understanding phase is read and checked only when the phase can run (package D1).
    if understanding_runs(settings):
        lexicon = load_lexicon(lexicon_path(settings.understand_lexicon), max_decimals=settings.understand_max_decimals)
        if settings.sql_program_periods and lexicon.question_periods is None:
            raise ConfigError(f"[{_ANSWERING}] sql_program_periods needs the table [question_periods] in the lexicon.")
    return settings


def families_on(answering: AnsweringSettings) -> bool:
    """True when a family of facts may answer (one of FAMILY_FLAGS is on)."""
    return any(getattr(answering, flag, False) for flag in PROVIDER_PREFIXES)


def understanding_runs(answering: AnsweringSettings) -> bool:
    """True when the SQL route runs the understanding phase (package D1 / D1-P)."""
    return (
        answering.agent
        and answering.sql_agent
        and answering.sql_understand
        and answering.understand_mode != "off"
    )


def program_parts_run(answering: AnsweringSettings) -> bool:
    """True when the program proposes the parts and ops before the single understanding call (phases 2 and 3,
    experiment of 29.11.2026)."""
    return understanding_runs(answering) and answering.understand_mode == "single" and answering.sql_program_parts


def load_run_settings(config_file: Path | None = None, model_overrides: Mapping[str, object] | None = None
                      ) -> RunSettings:
    """Every section from `config_file` (and the pins of a job over [model]); ConfigError when the largest prompt
    cannot fit the context."""
    model = load_model_settings(config_file, model_overrides)
    packing = load_packing_settings(config_file)
    check_context_reserve(model, evidence_max_tokens=packing.evidence_max_tokens,
                          guide_max_tokens=packing.guide_max_tokens,
                          follow_up_max_tokens=packing.follow_up_max_tokens)
    answering = load_answering_settings(config_file)
    reserve = model.instructions_max_tokens + model.question_max_tokens + answering.select_listing_max_tokens
    room = model.num_ctx - answering.select_max_tokens - model.context_margin_tokens
    if reserve > room:
        raise ConfigError(f"[{_ANSWERING}] select_listing_max_tokens: the listing prompt is {reserve} tokens "
                          f"(instructions, question, listing), over the {room} that num_ctx leaves after "
                          f"select_max_tokens and context_margin_tokens.")
    sql_gen = answering.sql_think_max_tokens if answering.sql_think else answering.sql_max_tokens
    sql_reserve = (model.instructions_max_tokens + model.question_max_tokens + answering.sql_schema_max_tokens
                   + answering.sql_history_max_tokens)
    sql_room = model.num_ctx - sql_gen - model.context_margin_tokens
    if answering.agent and answering.sql_agent and sql_reserve > sql_room:
        raise ConfigError(f"[{_ANSWERING}] sql_schema_max_tokens: the SQL prompt is {sql_reserve} tokens "
                          f"(instructions, question, schema, history), over the {sql_room} that num_ctx leaves after "
                          f"SQL generation tokens and context_margin_tokens.")
    tools = load_tool_settings(config_file)
    if answering.answer_default_decimals > tools.plan_max_decimals:
        raise ConfigError(f"[{_ANSWERING}] answer_default_decimals must be at most plan_max_decimals "
                          f"({tools.plan_max_decimals}), not {answering.answer_default_decimals}.")
    return RunSettings(model, answering, packing, load_retrieval_settings(config_file),
                       load_reader_settings(config_file), tools, load_vision_settings(config_file))


def _checked(name: str, value: object) -> object:
    kind = _KINDS.get(name, "int")
    where = f"[{_ANSWERING}] {name}"
    if kind == "text":
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where} must be non-empty text, not {value!r}.")
        return value.strip()
    if kind == "path":
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be text (a file, or empty for the package's), not {value!r}.")
        return value.strip()
    if kind == "enum":
        choices = _ENUMS[name]
        if not isinstance(value, str) or value not in choices:
            raise ConfigError(f"{where} must be one of {', '.join(choices)}, not {value!r}.")
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, not {value!r}.")
        return value
    if kind == "chars":
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{where} must be non-empty text of characters (spaces count), not {value!r}.")
        return value
    if kind == "kinds":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{where} must be a non-empty list of request kinds, not {value!r}.")
        unknown = [v for v in value if v not in KNOWN_KINDS]
        if unknown:
            raise ConfigError(f"{where}: unknown kind(s) {', '.join(unknown)}; packing knows "
                              f"{', '.join(KNOWN_KINDS)}.")
        return tuple(dict.fromkeys(value))
    if kind == "text_list":
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            raise ConfigError(f"{where} must be a list of non-empty strings, not {value!r}.")
        return tuple(dict.fromkeys(v.strip().lower() for v in value))
    if kind in ("ratio", "nonneg_float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ConfigError(f"{where} must be a finite number, not {value!r}.")
        fval = float(value)
        if fval < 0.0 or (kind == "ratio" and fval > 1.0):
            bound = "between 0 and 1" if kind == "ratio" else "0 or more"
            raise ConfigError(f"{where} must be {bound}, not {value!r}.")
        return fval
    # bool is an int in Python; "true" is never a limit (as in genai_skopje.config, 15.11.2026).
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be a whole number, not {value!r}.")
    if kind == "count" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind == "int" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    if name in _CAPS and value > _CAPS[name]:
        raise ConfigError(f"{where} must be at most {_CAPS[name]} (a challenge rule), not {value}.")
    if name in _SQL_MAX and value > _SQL_MAX[name]:
        raise ConfigError(f"{where} must be at most {_SQL_MAX[name]}, not {value}.")
    if name in _SQL_MIN and value < _SQL_MIN[name]:
        raise ConfigError(f"{where} must be at least {_SQL_MIN[name]}, not {value}.")
    return value


def local_sections(config_file: Path) -> dict[str, dict]:
    """The tables of JOB_SECTIONS in `config_file` as written there, for a cloud job (the owner's decision of
    16.11.2026); never [paths], [remote], [model] or anything else. Checked by load_run_settings, not here."""
    if not config_file.is_file():
        return {}
    settings = _read_config(config_file)
    return {name: dict(_table(settings, name, config_file)) for name in JOB_SECTIONS if name in settings}


def config_text(sections: object) -> str:
    """A config file holding the tables of a job, for the loaders to check as they check config.local.toml: each
    value a string, a number, a boolean or a list of them, written as TOML (JSON's forms of these are TOML's)."""
    if not isinstance(sections, Mapping):
        raise ConfigError(f"The settings of a job must be a table of tables, not {sections!r}.")
    lines = []
    for name, table in sections.items():
        if name not in JOB_SECTIONS or not isinstance(table, Mapping):
            raise ConfigError(f"The settings of a job may hold the tables {', '.join(JOB_SECTIONS)} only, not "
                              f"{name!r}.")
        lines.append(f"[{name}]")
        for key, value in table.items():
            if not isinstance(key, str) or not _BARE_KEY.fullmatch(key) or not _plain(value):
                raise ConfigError(f"[{name}] {key!r} = {value!r} cannot go with a job.")
            lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    return "".join(line + "\n" for line in lines)


def _plain(value: object) -> bool:
    items = value if isinstance(value, list) else [value]
    return all(isinstance(item, (str, int, float)) and not (isinstance(item, float) and not math.isfinite(item))
               for item in items)
