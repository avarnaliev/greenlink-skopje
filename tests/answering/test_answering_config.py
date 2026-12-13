"""The answering settings (package D2 plan, 16.11.2026): settings.toml of the package, [answering] of the local config
over it, and the check that the largest prompt fits the context when the run's settings are loaded."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import (JOB_SECTIONS, PROVIDER_PREFIXES, AnsweringSettings, config_text,
                                           load_answering_settings, load_run_settings, local_sections)
from genai_skopje.budget import settings_hash
from genai_skopje.config import ConfigError
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.vision.config import load_vision_settings

FAMILY_STOP_WORDS = (
    'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'from', 'by', 'with', 'and', 'or', 'is', 'are',
    'was', 'were', 'be', 'been', 'it', 'its', 'this', 'that', 'these', 'those', 'what', 'which', 'who', 'whom',
    'how', 'when', 'where', 'why', 'do', 'does', 'did', 'give', 'tell', 'list', 'there', 'than', 'as', 'per',
    'each', 'any', 'all', 'me', 'us', 'can', 'could', 'would', 'should', 'will', 'has', 'have', 'had', 'not',
    'if', 'then', 'so', 'into', 'about',
)
FAMILY_ABBREVIATIONS = (
    'no', 'nos', 'mr', 'mrs', 'ms', 'dr', 'prof', 'st', 'vs', 'etc', 'approx', 'fig', 'ca', 'cf', 'inc', 'ltd',
    'co', 'min', 'max', 'avg',
)
FAMILY_NO_FACTS_NOTE = ('The program found no fact for this part: if the guide does not answer it, say that the files do not hold it.')


def local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_defaults_are_read_from_the_package() -> None:
    assert replace(load_answering_settings(), family_records_words=()) == AnsweringSettings(
        max_calls_per_question=10, format_retries=1, request_kinds=("sheet", "cells"), max_answer_chars=600,
        max_claim_chars=200, max_citations=6,
        no_source_text="The supplied sources could not be read by this system, so the answer is not supported here.",
        unanswered_text="This system could not produce a supported answer from the supplied sources.",
        max_consecutive_failures=3, agent=True, sql_agent=True, sql_think=True, sql_think_first_turn_only=True,
        sql_think_length_fallback=True, sql_think_force_close=False,
        sql_think_temperature=0.0, sql_think_top_p=0.0, sql_think_top_k=0,
        sql_max_steps=6, sql_max_rows=50, sql_timeout_ms=5000, sql_schema_max_tokens=4500,
        sql_history_max_tokens=1500, sql_sample_rows=3, sql_max_tokens=1024, sql_think_max_tokens=3072,
        sql_max_attach_sources=9, sql_progress_steps=1000, sql_max_row_cites=3, sql_max_statements=4,
        sql_max_sql_length=32768, sql_max_value_bytes=65536, sql_max_result_bytes=262144,
        sql_distinct_max_rows=500, sql_distinct_max_values=16, sql_distinct_max_cols=4,
        sql_distinct_max_val_chars=36, sql_cell_max_chars=80, sql_result_cell_max_chars=160,
        sql_sample_max_cols=12, sql_wide_table_cols=28, sql_schema_max_full_tables=6,
        sql_schema_max_full_cols=12, sql_schema_max_tables_per_source=1,
        sql_wide_keep_head_cols=3, sql_wide_keep_tail_cols=6, sql_wide_keep_text_cols=4,
        sql_expr_depth_limit=100, sql_wkt_sniff_rows=50, sql_history_tight_min_tokens=200,
        sql_history_tight_divisor=3, sql_empty_hint_max_tables=2, sql_empty_hint_max_cols=3,
        sql_empty_hint_max_vals=8, sql_empty_hint_max_chars=40, sql_link_max_cands=200,
        sql_link_max_tables=6, sql_link_max_cols=4, sql_link_max_val_chars=60, sql_link_max_vm_steps=50000000,
        sql_execute_max_vm_steps=100000000, sql_join_min_shared=6,
        sql_join_min_overlap=0.3, sql_rank_idf_smooth=0.25,
        sql_rank_bm25_k1=0.6, sql_rank_bm25_b=0.85, sql_rank_head_weight=3.0,
        sql_rank_col_weight=0.5, sql_rank_val_weight=0.5, sql_rank_companion_weight=0.5,
        sql_rank_hit_weight=1.0, sql_rank_twin_diff_weight=1.5, sql_twin_col_jaccard=0.8,
        sql_twin_tie_margin=0.05, sql_twin_max_tied=3, sql_companion_max_tokens=600,
        sql_companion_max_excerpts=4, sql_companion_excerpt_chars=350,
        sql_value_match_scan_max_cols=40, sql_value_match_max_values=64,
        sql_value_match_max_val_chars=80, sql_value_match_max_cols=6, sql_value_match_max_samples=6,
        sql_rank_extra_weight=0.5, sql_rank_meta_penalty=0.5, sql_schema_full_budget_share=0.65,
        sql_value_linking=True, sql_distinct_sample_rows=5000, sql_compact_max_cols=12,
        sql_compact_title_chars=90,
        sql_error_max_cols=60, sql_manifest_cell_max_chars=2000, sql_index_min_rows=2000,
        sql_index_max_cols=6, sql_index_large_rows=250000, sql_index_large_max_cols=3,
        sql_gtfs_max_span_days=3660,
        sql_key_exact_names=("id",),
        sql_key_suffixes=("_id", "_code", "_key", "_no", "_num", "_ref", "_sec"),
        sql_key_prefixes=("id_", "num_", "cod_"),
        sql_ifc_max_entities=200000,
        sql_ifc_max_properties=500000,
        sql_ifc_max_quantities=500000,
        sql_ifc_max_relations=500000,
        sql_multipart=True,
        sql_multipart_max_parts=4,
        sql_multipart_min_calls_per_part=1,
        sql_multipart_max_calls_per_part=3,
        sql_multipart_synthesis_calls=1,
        sql_doc_passages=True,
        sql_doc_max_passages=6,
        sql_doc_max_passages_per_source=3,
        sql_doc_passage_max_chars=600,
        sql_doc_max_tokens=1200,
        sql_doc_max_source_bytes=67108864,
        sql_doc_max_text_chars=500000,
        sql_html_tables=True,
        sql_gtfs_trips=True,
        sql_pdf_tables=True,
        pack_reject_bare_yes_no=False,
        select_max_sheets=3, select_listing_max_tokens=2500,
        select_title_chars=80, select_max_tokens=200, plan_max_tokens=1024, plan_think=False,
        plan_think_max_tokens=3072, plan_revisions=2, fallback_reserve_calls=3, fallback_reserve_tokens=3072,
        answer_default_decimals=2, answer_max_list_items=10, trace=False,
        answer_check=True, answer_check_repairs=1, answer_check_soft=True, sql_date_notes=True,
        sql_source_ranking=True, sql_source_rank_boost=0.25, sql_date_notes_max_lines=12, sql_gtfs_feed_by_date=True,
        sql_date_iso_columns=True, question_values=True, expected_answer_type=True, sql_auto_repair=True,
        sql_auto_repair_column_similarity=0.85, sql_auto_repair_wide_columns=True,
        sql_auto_repair_wide_hint_max_columns=10, sql_empty_diagnose=True, sql_empty_diagnose_max_values=5,
        sql_empty_diagnose_max_distinct=20000, share_hundred_hint=True,
        share_hundred_column_words=("pct", "percent", "share", "ratio", "proportion"),
        answer_check_number_from_sql=True,
        answer_check_gave_up_with_rows=True,
        answer_check_give_up_phrases=("cannot", "can't", "could not", "couldn't", "unable to", "no data",
                                      "not available", "not possible", "no information", "insufficient",
                                      "does not contain", "do not contain", "not found", "not enough data",
                                      "not enough information"),
        answer_check_question_types=True, expected_answer_parts=True, answer_check_share_extreme=True,
        answer_check_share_words=("share", "shares", "percentage", "proportion", "percent of", "per cent of"),
        answer_check_share_unbounded_words=("change", "difference", "differ", "growth", "increase", "decrease",
                                            "rise", "fall", "target", "budget", "percentage point",
                                            "percentage points", "percentage-point", "percentage-points", "grow",
                                            "grew", "rose", "fell"),
        expected_answer_part_words=PART_WORDS, sql_share_denominator_fix=True,
        sql_understand=False, understand_max_tokens=600, understand_max_attempts=3, understand_lexicon="",
        understand_mode="single", understand_subphase_max_calls=5, understand_subphase_max_tokens=1200,
        understand_subphase_retries=1, understand_p3_max_tokens=220, understand_p4_max_tokens=380,
        understand_p5_max_tokens=240, understand_p3_max_parts=6, understand_quote_max_chars=80,
        understand_sub_early_call_limit=2, understand_sub_max_tables=4, understand_sub_max_cols=16,
        understand_max_decimals=6, understand_fallback="monolithic_if_early",
        sql_program_parts=False, program_parts_max_tokens=160, program_parts_attempts=2,
        program_parts_max_candidates=3,
        program_parts_requests=("give", "state", "report", "provide", "include", "list", "name", "show", "identify"),
        program_parts_name_requests=("name", "identify"),
        program_parts_references=("its", "their", "it", "they", "them", "both", "each", "these", "those",
                                  "the respective", "the corresponding"),
        program_parts_possessives=("its", "their", "the respective", "the corresponding"),
        program_parts_plural=("their", "they", "them", "both", "each", "these", "those", "are", "were"),
        program_parts_percent_words=("percentage", "percent", "per cent", "share", "proportion", "%"),
        program_parts_conditions=("if yes", "if so", "if not", "if no", "if any", "otherwise"),
        program_parts_mode_words=("common", "frequent", "popular", "usual", "typical", "prevalent"),
        program_parts_determiners=("the", "its", "their", "a", "an"), program_parts_respectively=("respectively",),
        program_parts_min_words=("fewest",),
        program_parts_and_prepositions=("for", "in", "on", "with", "by", "at", "to", "of", "from", "during"),
        program_parts_measure_questions=("how high", "how large", "how long", "how far", "how old", "how deep",
                                         "how wide", "how tall", "how big", "how often", "how fast"),
        program_parts_comma_do=("when", "where"), program_parts_comma_noun=("which",),
        program_parts_points_words=("percentage point", "percentage points", "percentage-point",
                                    "percentage-points"),
        program_parts_both_words=("both",), program_parts_each_words=("each",),
        program_parts_comparison_words=("than", "compared with", "compared to", "versus", "vs"),
        program_parts_scope_stop_words=(
            "a", "an", "the", "and", "or", "of", "in", "to", "as", "at", "by", "for", "from", "with", "on", "is", "are",
            "be", "it", "its", "them", "they", "their", "that", "this", "these", "those", "each", "all", "every",
            "both", "report", "give", "compute", "keep", "round", "rounded", "unrounded", "half", "up", "show", "state",
            "use", "only", "unless", "question", "says", "otherwise", "value", "values", "result", "results", "answer",
            "answers", "number", "numbers", "decimal", "decimals", "place", "places", "whole", "sign", "total",
            "totals"),
        program_parts_imperatives=("compute", "calculate", "find", "determine", "tell", "count", "sum", "estimate",
                                   "compare", "rank", "give", "state", "report", "provide", "include", "list", "name",
                                   "show", "identify", "return", "output", "write", "select", "get", "work out"),
        program_parts_entity_words=("which", "what"), program_parts_value_entity_words=("what",),
        program_parts_amount_words=("how many", "how much"), program_parts_do_words=("do", "does", "did"),
        check_format_words=("separator", "separators"),
        check_time_units=("second", "minute", "hour", "day", "week", "month", "year"),
        check_state_verbs=("have", "has", "was", "were", "are"),
        check_count_words=("zero", "one", "two", "three", "four", "five", "six"),
        check_decimal_words=("decimal", "decimals", "decimal place", "decimal places"),
        check_whole_words=("whole",),
        check_whole_units=("square metres", "square metre", "square meters", "square meter", "square kilometres",
                           "square kilometers", "hectares", "hectare", "metres", "meters", "kilometres", "kilometers",
                           "tonnes", "kilograms", "litres", "liters", "minutes", "hours", "seconds", "days", "weeks",
                           "months", "years", "euros", "dollars", "denars", "people", "percent"),
        check_to_words=("to", "at"),
        sql_choose_links=False, choose_links_top_tables=5, choose_links_table_cols=8, choose_links_max_columns=5,
        choose_links_max_values=5, choose_links_samples=3, choose_links_p5_max_tokens=200,
        choose_links_p6_max_tokens=500, choose_links_attempts=2, choose_links_jokers=1, choose_links_view_rows=200,
        choose_links_allow_unshared=False,
        choose_links_date_words=("date", "year", "when", "day", "month", "time"),
        sql_long_tables=True, sql_long_table_views=True, sql_long_view_max_rows=2000,
        sql_long_max_keys=16, sql_long_max_wide_cols=48, sql_long_max_eav_cols=24,
        sql_long_max_ent_cands=12, sql_long_year_min_ratio=1.5, sql_long_year_min_distinct=0.85,
        sql_long_eav_min_ratio=1.8, sql_long_eav_min_distinct=0.9,
        sql_long_eav_min_avg_keys=2.0, sql_long_eav_min_grid_fill=2.0 / 3.0, sql_long_eav_min_repeat_share=0.5,
        sql_spatial_functions=True, sql_spatial_max_seg_ops=100000,
        sql_spatial_cache_max_vertices=200000, sql_spatial_geodesic_fine_pairs=2500,
        sql_spatial_bare_proj_min_coord=1000.0, sql_gtfs_indexes=True,
        sql_shape_notes=False, sql_shape_notes_max_chars=1400, sql_shape_notes_max_lines=16,
        sql_shape_notes_max_tokens=400, sql_shape_notes_sample_rows=2000, sql_shape_notes_max_tables=6,
        sql_shape_notes_max_code_values=12, sql_shape_notes_total_tol=0.01, sql_shape_notes_vm_steps=100000000,
        sql_shape_notes_total_vm_steps=250000000,
        sql_shape_notes_max_queries=64, sql_shape_notes_probe_rows=25000,
        sql_shape_notes_total_max_group_rows=200, sql_shape_notes_total_col_min_share=0.95,
        sql_shape_notes_text_num_min_share=0.70, sql_shape_notes_text_clean_min_share=0.95,
        sql_shape_notes_active_null_min_share=0.80, sql_shape_notes_m2o_max_distinct_share=0.80,
        sql_audit_notes=False, sql_audit_notes_max_chars=600, sql_audit_notes_max_rows=30000,
        sql_audit_notes_max_seconds=3.0,
        sql_plan_execute=False, sql_plan_answer_only=True, sql_plan_max_parts=6,
        sql_program_periods=False, program_periods_max_tokens=128, program_periods_attempts=2,
        program_periods_min_year=1900, program_periods_max_year=2100,
        family_gtfs=False, family_series=False, family_trees=False, family_georeg=False, family_snapshots=False, family_geocat=False, family_max_calls=7, gtfs_pick=True, gtfs_pick_max_tokens=200,
        family_answer_max_tokens=700, family_think=False, gtfs_max_file_bytes=500000000,
        gtfs_max_rows=600000, gtfs_max_stop_time_rows=100000, gtfs_max_entities=8, gtfs_fact_limit=40, gtfs_date_list_limit=6, gtfs_small_table_rows=12, gtfs_child_limit=12,
        gtfs_overview_limit=8, gtfs_exception_dates_max=3, family_sheet_max_chars=6000,
        family_guide_max_chars=4000, family_refs_per_fact=3, gtfs_min_name_chars=3,
        gtfs_id_words=('stop', 'stops', 'trip', 'trips', 'route', 'routes', 'line', 'service', 'services', 'pathway', 'pathways', 'level', 'levels', 'station', 'stations', 'platform', 'platforms', 'entrance', 'entrances', 'exit', 'node', 'id', 'ids', 'between', 'and', 'from', 'to', 'at', 'tram', 'trams', 'bus', 'buses', 'trolleybus', 'metro', 'subway', 'train', 'trains', 'u-bahn', 's-bahn'),
        gtfs_words_entrance=('entrance', 'entrances', 'exit', 'exits'),
        gtfs_words_platform=('platform', 'platforms'),
        gtfs_words_boarding_area=('boarding area', 'boarding areas'),
        gtfs_words_generic_node=('generic node', 'generic nodes'),
        gtfs_words_station=('station', 'stations'), gtfs_units_m=('m', 'metre', 'metres', 'meter', 'meters'),
        gtfs_units_km=('km', 'kilometre', 'kilometres', 'kilometer', 'kilometers'),
        gtfs_units_seconds=('s', 'sec', 'secs', 'second', 'seconds'),
        gtfs_units_minutes=('min', 'mins', 'minute', 'minutes'),
        gtfs_buffer_words=('buffer', 'margin', 'allow', 'allowance'),
        gtfs_depart_words=('depart', 'departure', 'leave', 'arrive', 'arrival', 'catch', 'be there', 'be at', 'latest'),
        gtfs_named_day_words=('holiday', 'christmas', 'new year', 'easter', 'thanksgiving', 'labour day', 'labor day'),
        gtfs_mode_words=('stairs', 'escalator', 'elevator', 'lift', 'walkway', 'travelator', 'moving sidewalk', 'fare gate', 'exit gate', 'pathway mode', 'modes'),
        gtfs_feed_words=('gtfs',),
        gtfs_menu_noise_words=('the', 'of', 'in', 'with', 'and', 'rows', 'row', 'distinct', 'files', 'file', 'txt', 'count', 'empty', 'are', 'not', 'feed', 'how', 'many', 'what', 'is', 'a', 'an', 'to', 'by', 'for'),
        gtfs_path_words=('walk', 'walking', 'path', 'pathway', 'how long', 'travel time', 'time to get', 'fastest', 'quickest'),
        gtfs_distance_words=('distance', 'straight line', 'straight-line', 'as the crow flies', 'nearest', 'closest', 'how far'),
        gtfs_transfer_words=('transfer', 'transfers', 'interchange', 'connection', 'on board', 'stay on', 'stay aboard', 'in-seat', 'seated', 'gap', 'between the arrival', 'onward', 'separate', 'separates'),
        gtfs_duration_words=('duration', 'elapsed', 'time between', 'difference between', 'how much time'),
        gtfs_compare_words=('compared to', 'compared with', 'relative to', 'versus', 'against', 'vs'),
        gtfs_role_words=('platform', 'platforms', 'entrance', 'entrances', 'exit', 'exits', 'lift', 'lifts', 'elevator', 'elevators', 'stairs', 'station', 'stations', 'stop', 'stops', 'gate', 'gates', 'level', 'levels'),
        gtfs_bike_words=('bicycle', 'bicycles', 'bike', 'bikes', 'cycling'),
        gtfs_wheelchair_words=('wheelchair', 'wheelchairs', 'accessible', 'accessibility', 'step-free'),
        gtfs_flag_words=('flag', 'flags', 'parent', 'level', 'levels', 'floor', 'floors'),
        gtfs_clock_words=('utc', 'local time', 'time zone', 'clock'),
        gtfs_model_words=('model', 'models', 'scheme', 'profile', 'variant'),
        gtfs_permit_words=('permits', 'permit', 'allows', 'allow', 'uses', 'use', 'includes', 'accepts', 'enables'),
        gtfs_exclude_words=('without', 'excluding', 'dropping', 'avoiding', 'except', 'no', 'exclude', 'avoid'),
        gtfs_remove_words=('removes', 'remove', 'drops', 'drop', 'excludes', 'exclude', 'eliminates', 'eliminate'),
        gtfs_all_modes_words=('all modes', 'every mode', 'any mode', 'all pathway modes', 'unrestricted'),
        gtfs_unrestricted_words=('restriction', 'restrictions', 'restricted', 'limit', 'limits'),
        gtfs_default_words=('unless stated otherwise', 'unless specified', 'unless told otherwise', 'unless noted otherwise', 'by default', 'default'),
        gtfs_mode_names=('walkway:1', 'walkways:1', 'stairs:2', 'stair:2', 'staircase:2', 'staircases:2', 'travelator:3', 'travelators:3', 'moving sidewalk:3', 'escalator:4', 'escalators:4', 'elevator:5', 'elevators:5', 'lift:5', 'lifts:5', 'fare gate:6', 'fare gates:6', 'exit gate:7', 'exit gates:7'),
        gtfs_link_words=('to', 'and', 'from', 'at', 'or', 'via', 'into', 'onto', 'between', 'then', 'towards', 'out', 'back', 'on', 'in', 'of', 'the', 'a', 'an', 'with', 'by', 'for', 'than'),
        gtfs_centre_words=('centre', 'center'),
        gtfs_within_words=('within', 'inside', 'up to', 'no more than', 'at most'),
        gtfs_return_words=('return', 'back', 'round trip', 'way back'),
        gtfs_which_words=('which', 'whichever', 'what entrance', 'what entrances', 'what exit', 'what exits'),
        gtfs_via_words=('via', 'through', 'by way of'),
        gtfs_via_end_words=('to', 'from', 'then', 'using', 'with', 'after'),
        gtfs_rank_max_routes=40,
        gtfs_holidays=("01-01 new year's day", '01-06 epiphany', '05-01 may day', '08-15 assumption day', '10-31 halloween', "11-01 all saints' day", "11-02 all souls' day", '11-11 armistice day', '12-08 immaculate conception', '12-24 christmas eve', '12-25 christmas day', '12-25 christmas', '12-26 boxing day', "12-26 st stephen's day", "12-31 new year's eve"),
        gtfs_label_noise_words=('selected', 'chosen', 'given', 'same', 'one', 'ones', 'journey', 'journeys', 'run', 'runs', 'case', 'cases', 'pair', 'pairs', 'vehicle', 'vehicles', 'day', 'date'),
        gtfs_calendar_words=('calendar', 'end_date', 'start_date', 'end date', 'start date', 'latest', 'earliest', 'covers', 'coverage'),
        gtfs_pronoun_words=('its', 'it', 'this', 'that', 'these', 'those', 'their', 'them'),
        gtfs_all_children_words=('all', 'all of', 'all of its', 'every', 'each', 'both', 'its stops', 'its platforms', 'stops', 'platforms'),
        gtfs_active_words=('active', 'service day', 'service days', 'runs on', 'operate', 'operating'),
        gtfs_file_words=('table', 'file', 'in it', 'in the file', 'in the table', 'whole table', 'whole file', 'trips.txt', 'whole'),
        gtfs_utc_words=('utc', 'gmt', 'universal'), gtfs_local_words=('local', 'calendar date', 'clock', 'wall'),
        family_label_inline_chars=60,
        family_parts_max=4, family_kinds_per_part=3, family_part_facts=5, family_part_max_tokens=300,
        family_kinds_max_tokens=150, family_stop_words=FAMILY_STOP_WORDS, family_abbreviations=FAMILY_ABBREVIATIONS,
        family_no_facts_note=FAMILY_NO_FACTS_NOTE, family_sure_extra=2, family_kinds_call_when_sure=True,
        family_empty_retry_kinds=4, family_no_facts_answer='The data files do not state this.',
        family_evidence_fallback_facts=2, family_guide_sentences=2, family_guide_sentence_chars=300,
        family_irregular_plurals=('indices:index', 'vertices:vertex', 'children:child', 'people:person', 'buses:bus'), family_part_pool=16, family_value_guard=False, family_value_guard_top=True, family_value_guard_need="any", family_answer_mode="model", family_answer_program_providers=(), family_select_model_first=False, family_program_max_chars=0, family_program_cut_words=(), family_program_sure_only=False, family_value_guard_mode="replace", family_value_guard_skip_numbered=False,
        family_short_answer=False, family_short_note="Answer with the value asked for and at most one short sentence; do not list other facts.", family_short_max_chars=160,
        family_yes_no_first=False, family_yes_no_words=("is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would", "will", "has", "have", "had", "may", "might", "must", "shall"),
        family_yes_no_note="This part asks yes or no: start the answer with Yes or No, then the value that shows it.",
        family_program_answer=False, family_tables=False, tables_requests=True, tables_request_max_tokens=600, tables_request_retry=True,
        tables_max_file_bytes=50000000, tables_max_rows=200000, tables_max_tables=8, tables_docs_max_chars=6000,
        tables_request_docs_chars=3000, tables_max_list=20, tables_max_requests=8, tables_max_groups=30,
        tables_text_sources_only=True, tables_typed=True, tables_part_facts=8,
        tables_program_answer=False, tables_program_answer_docs=False, tables_answer_facts=3, tables_small_sample=30,
        tables_min_documented_share=0.5, tables_min_rows=30, tables_require_part_facts=True,
        family_records_words=(), family_records_prefix_links=("with",),
        family_ifc=False, ifc_max_file_bytes=67108864, ifc_max_list_items=12,
        ifc_space_words=('room', 'space', 'corridor', 'hallway', 'office', 'unit', 'zone', 'lobby'),
        ifc_flat_words=('flat label', 'flat-label', 'flat', 'apartment', 'dwelling', 'unit'),
        ifc_area_words=('area', 'floor', 'surface'),
        ifc_comma_words=('decimal-comma', 'decimal comma', 'comma'),
        ifc_point_words=('decimal-point', 'decimal point'),
        ifc_rate_words=('per', '/'), ifc_area_unit_words=('m²', 'm2', 'sq m', 'square metre', 'square meter'),
        ifc_budget_words=('budget', 'cap', 'limit', 'allowance', 'sufficient', 'enough', 'exceed', 'cover'),
        ifc_geometry_words=('footprint', 'area', 'rectangle', 'geometry'),
        ifc_distance_words=('distance', 'separation', 'apart', 'gap'),
        ifc_height_words=('elevation', 'height', 'z', 'above', 'below', 'level'),
        ifc_sum_words=('sum', 'total'),
        ifc_count_words=('how many', 'count', 'number', 'distinct', 'inventory'),
        ifc_flag_words=('marked', 'flag', 'flagged', 'true'),
        ifc_workbook_words=('workbook', 'requirement', 'sheet'),
        ifc_energy_words=('kwh', 'energy', 'consumption'),
        ifc_file_words=('file', 'export', 'unit', 'project', 'declare'),
        ifc_unset_values=('undefined', 'unset', 'unknown', 'not defined', 'notdefined', 'n/a', 'none'),
        ifc_energy_terms=('kwh', 'mwh', 'energy', 'consumption'),
        ifc_max_space_faces=20000, ifc_max_space_work=200000, ifc_max_model_work=2000000,
        ifc_example_headers=('example', 'sample', 'illustration'),
        ifc_pset_headers=('property set', 'set of properties'),
        ifc_ref_headers=('reference', 'quantity', 'attribute'),
        ifc_type_headers=('data type', 'type', 'datatype'),
        ifc_quantity_option_words=('base quantities', 'quantities export'),
        ifc_name_separators=('-', '.', '_', '/'),
        ifc_placeholder_values=('-', '—', '–', 'n/a', 'none'),
        ifc_book_unreadable_note='The modelling-requirements workbook could not be read, so no workbook facts are available.',
        family_linked=False, family_designs=False, linked_min_codebook_entries=3, linked_codebook_csv_max_bytes=1000000,
        linked_codebook_max_bytes=5000000, linked_max_file_bytes=100000000, linked_max_rows=2000000, linked_match_limit=20, linked_codebook_fields=4,
        linked_codebook_codes=12, linked_ask=True, linked_ask_max_tokens=600, linked_ask_attempts=2,
        linked_max_requests=4, linked_documents_max_chars=200000,
        linked_short_sentences=False, linked_sentence_max_chars=220,
        family_inventory=False, inventory_min_records=20, inventory_max_bytes=100000000,
        inventory_code_max_values=12, inventory_min_value_letters=4, inventory_negation_window=3,
        inventory_list_max=10, inventory_rules_sentences=3, inventory_about_chars=300,
        inventory_key_words=('code', 'id', 'key', 'ref', 'number', 'no'),
        inventory_negation_words=('not', 'neither', 'nor', 'excluding', 'exclude', 'except', 'without', 'excl'),
        inventory_positive_words=('positive',), inventory_zero_words=('zero', 'zeros'),
        inventory_max_words=('maximum', 'max', 'highest', 'largest', 'greatest', 'top'),
        inventory_min_words=('minimum', 'min', 'lowest', 'smallest', 'least'),
        inventory_blank_words=('blank', 'nonblank', 'non-blank', 'missing', 'null', 'empty', 'trim', 'trimming',
                               'trimmed', 'whitespace'),
        inventory_auxiliary_words=('does', 'do', 'is', 'are', 'was', 'would', 'could', 'can', 'should', 'may', 'might',
                                   'will', 'has', 'have'),
        inventory_mean_words=('mean', 'average'),
        inventory_count_words=('count', 'counts', 'how many', 'number', 'total', 'share', 'percent', 'percentage'),
        inventory_remove_words=('remove', 'removed', 'removing', 'exclude', 'excluding', 'excluded', 'drop', 'left',
                                'remaining', 'remain'),
        inventory_coordinate_words=('x', 'y', 'lat', 'latitude', 'lon', 'lng', 'long', 'longitude', 'easting',
                                    'northing', 'geometry', 'wkt', 'geom', 'coord', 'coords', 'coordinate',
                                    'coordinates'),
        inventory_notes='The files are an export of records.',
        inventory_blank_strip_chars=' ', inventory_code_words=('code', 'class', 'level', 'band', 'category'),
        inventory_coordinate_min_letters=3, inventory_sheet_turns=4,
        family_codetables=False,
        codetables_max_file_bytes=500000000,
        codetables_distinct_cap=5000,
        codetables_fallback_encodings=('cp1252',),
        codetables_small_table_rows=25,
        codetables_coordinate_words=('x', 'y', 'lat', 'lon', 'lng', 'long', 'latitude', 'longitude', 'east', 'north', 'easting', 'northing', 'coord', 'coords', 'coordinate', 'coordinates'),
        codetables_coordinate_pairs=('x:y', 'lat:lon', 'lat:lng', 'lat:long', 'latitude:longitude', 'east:north', 'easting:northing'),
        codetables_stem_chars=6,
        codetables_doc_columns_max=3,
        codetables_min_name_chars=4,
        codetables_entity_max_distinct=200,
        codetables_file_words=('pdf:.pdf', 'csv:.csv', 'json:.json', 'txt:.txt', 'md:.md', 'markdown:.md'),
        codetables_code_marks=('=', ':', 'for', 'pour', 'für', 'para'),
        codetables_code_joins=('and', 'et', 'und', 'y'),
        codetables_split_max_values=12,
        codetables_top_labels=5,
        codetables_definition_chars=400,
        codetables_join_max_candidates=6,
        codetables_join_min_share=0.5,
        codetables_join_noise_words=('id', 'no', 'nr', 'num', 'number', 'code', 'name', 'type', 'the', 'of', 'date', 'value'),
        codetables_scope_labels=('description', 'descriptions', 'title', 'scope', 'coverage', 'notes', 'abstract', 'summary', 'purpose', 'overview'),
        codetables_format_words=('encoding', 'encodings', 'encoded', 'decode', 'decodes', 'decoded', 'decoding', 'character', 'characters', 'charset', 'unicode', 'utf', 'accent', 'accents', 'accented', 'byte', 'bytes', 'decimal', 'comma', 'separator'),
        codetables_values_words=('blank', 'blanks', 'missing', 'empty', 'null', 'nulls', 'zero', 'zeros', 'negative', 'positive', 'numeric', 'non-numeric', 'nonnumeric', 'valid', 'invalid', 'present', 'filled', 'populated', 'completeness', 'complete', 'unusable', 'not numeric'),
        codetables_keys_words=('unique', 'uniqueness', 'distinct', 'duplicate', 'duplicates', 'duplicated', 'repeat', 'repeats', 'repeated', 'repeating', 'combination', 'combinations', 'key', 'keys', 'identify', 'identifies', 'identifier', 'primary key'),
        codetables_pairs_words=('coordinate', 'coordinates', 'latitude', 'longitude', 'map', 'mapped', 'projected', 'projection', 'geocoded', 'georeferenced', 'geolocated', 'geographic', 'spatial'),
        codetables_counts_words=('how many', 'count', 'counts', 'number of', 'split', 'breakdown', 'break down', 'categories', 'category', 'each value', 'by type', 'distinct', 'label', 'labels'),
        codetables_codes_words=('code', 'codes', 'coded', 'coding', 'numbered', 'numbering'),
        codetables_define_words=('document', 'documents', 'documented', 'documentation', 'docs', 'metadata', 'readme', 'dictionary', 'glossary', 'definition', 'definitions', 'define', 'defines', 'defined', 'meaning', 'means', 'explain', 'explains', 'explained', 'describe', 'describes', 'described'),
        codetables_quantity_words=('how many', 'count', 'counts', 'number of', 'average', 'median', 'total', 'sum', 'percentage', 'percent', 'share', 'rate', 'ratio', 'minimum', 'maximum', 'highest', 'lowest', 'most', 'least', 'difference'),
        codetables_link_words=('join', 'joins', 'joining', 'joined', 'link', 'links', 'linking', 'linked', 'match', 'matches', 'matching', 'key', 'keys', 'identifier', 'identifiers', 'id', 'ids', 'pair', 'pairs', 'merge', 'merging'),
        codetables_decline_words=('average', 'averages', 'mean', 'median', 'sum', 'sums', 'percentage', 'percent', 'ratio', 'rate', 'highest', 'lowest', 'maximum', 'minimum', 'increase', 'decrease', 'proportion', 'share', 'area', 'areas', 'distance', 'distances', 'volume', 'volumes'))


def test_the_record_family_words_are_kind_and_single_word_pairs() -> None:
    words = load_answering_settings().family_records_words
    kinds = {entry.partition(":")[0] for entry in words}

    assert all(entry.partition(":")[0] and entry.partition(":")[2].strip() for entry in words)
    assert all(re.fullmatch(r"[A-Za-z0-9]+|%", entry.partition(":")[2]) for entry in words)
    assert len(words) == len(set(words))
    assert kinds == {"count", "percent", "missing", "distinct", "duplicate", "top", "fold", "band", "area", "diameter",
                     "columns", "coordinate_ask", "date_ask", "meta", "compare", "refer", "prefix", "space",
                     "coordinate", "date"}
    assert {"diameter:diameter", "count:many", "prefix:starts", "percent:%"} <= set(words)


def test_the_record_family_prefix_link_words_default_to_with() -> None:
    assert load_answering_settings().family_records_prefix_links == ("with",)


def test_the_record_family_rule_reader_settings_are_read() -> None:
    cfg = load_answering_settings()
    assert cfg.family_records_rule_words == ("rule", "screen", "filter", "criterion", "criteria")
    assert {"eq:is", "ne:is not", "in:is one of", "le:≤", "between:between"} <= set(cfg.family_records_rule_operators)
    assert all(entry.partition(":")[0] in {"eq", "ne", "in", "notin", "lt", "le", "gt", "ge", "between"}
               for entry in cfg.family_records_rule_operators)
    assert {"excludes", "not"} <= set(cfg.family_records_rule_negations)


def test_the_record_family_limits_and_phrases_are_settings_with_the_old_values() -> None:
    cfg = load_answering_settings()
    assert (cfg.family_records_flat_check_records, cfg.family_records_long_text_chars,
            cfg.family_records_fact_value_chars, cfg.family_records_top_fields, cfg.family_records_band_fields,
            cfg.family_records_rule_followup_fields, cfg.family_records_evidence_refs,
            cfg.family_records_date_sample_records, cfg.family_records_meta_depth, cfg.family_records_min_value_chars,
            cfg.family_records_min_code_chars, cfg.family_records_min_stem_chars,
            cfg.family_records_prefix_window_chars) == (50, 60, 60, 1, 2, 1, 3, 200, 2, 2, 4, 4, 40)
    assert cfg.family_records_number_links == ("code", "value", "class", "of", "=", "equal to")
    assert {"ge:is at least", "le:is at most", "lt:is below", "lt:is less than", "gt:is above", "gt:is more than",
            "gt:is greater than", "between:is between", "notin:not in", "notin:is not one of"} <= set(
        cfg.family_records_rule_operators)
    assert cfg.family_records_number_links == AnsweringSettings.family_records_number_links


def test_the_record_family_accepts_guide_parts_by_default() -> None:
    assert load_answering_settings().family_records_accept_guide_parts is True
    assert AnsweringSettings.family_records_accept_guide_parts is True


def test_the_record_family_measure_settings_have_their_defaults() -> None:
    cfg = load_answering_settings()
    assert cfg.family_records_yes_no_words == AnsweringSettings.family_records_yes_no_words
    assert cfg.family_records_measure_words == AnsweringSettings.family_records_measure_words
    assert {"is", "could", "had"} <= set(cfg.family_records_yes_no_words)
    assert cfg.family_records_measure_words == (
        "mean:mean", "mean:average", "mean:averaged", "mean:median", "share:percentage", "share:percent",
        "share:share", "share:proportion", "share:fraction", "share:%", "range:range", "range:minimum", "range:min",
        "zero:zero", "zero:nonzero", "remainder:left", "remainder:remainder", "remainder:rest")


def test_the_record_family_compare_symbols_have_their_default() -> None:
    cfg = load_answering_settings()
    assert cfg.family_records_compare_symbols == AnsweringSettings.family_records_compare_symbols
    assert cfg.family_records_compare_symbols == (">=", "<=", "!=", ">", "<", "=", "≥", "≤")


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_answering_settings(local(tmp_path, "[answering]\nmax_citations = 4\nformat_retries = 0\n"))

    assert (settings.max_citations, settings.format_retries, settings.max_answer_chars) == (4, 0, 600)


def test_an_unknown_key_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown answering setting.*max_rounds"):
        load_answering_settings(local(tmp_path, "[answering]\nmax_rounds = 2\n"))


@pytest.mark.parametrize("calls, ok", [(1, True), (15, True), (16, False), (0, False)])
def test_calls_per_question_are_1_to_15(tmp_path: Path, calls: int, ok: bool) -> None:
    config = local(tmp_path, f"[answering]\nagent = false\nmax_calls_per_question = {calls}\n")
    if ok:
        assert load_answering_settings(config).max_calls_per_question == calls
    else:
        with pytest.raises(ConfigError, match="max_calls_per_question"):
            load_answering_settings(config)


@pytest.mark.parametrize("line", ["max_citations = true", "max_citations = 2.5", "max_citations = \"3\"",
                                  "max_citations = 0", "format_retries = -1", "format_retries = false",
                                  "max_answer_chars = 0", "max_consecutive_failures = 0"])
def test_a_wrong_number_is_an_error(tmp_path: Path, line: str) -> None:
    with pytest.raises(ConfigError, match=r"\[answering\]"):
        load_answering_settings(local(tmp_path, f"[answering]\n{line}\n"))


@pytest.mark.parametrize("line", ['unanswered_text = ""', 'unanswered_text = "  "', "no_source_text = 3",
                                  'request_kinds = []', 'request_kinds = "sheet"', 'request_kinds = ["sheet", 3]',
                                  'request_kinds = ["chart"]', 'sql_key_exact_names = "id"',
                                  'sql_key_exact_names = [""]'])
def test_a_wrong_text_or_kind_is_an_error(tmp_path: Path, line: str) -> None:
    with pytest.raises(ConfigError, match=r"\[answering\]"):
        load_answering_settings(local(tmp_path, f"[answering]\n{line}\n"))


def test_kinds_keep_their_order_once_each_and_texts_lose_their_spaces(tmp_path: Path) -> None:
    settings = load_answering_settings(local(tmp_path, '[answering]\nrequest_kinds = ["cells", "sheet", "cells"]\n'
                                                       'unanswered_text = "  None here.  "\n'))

    assert (settings.request_kinds, settings.unanswered_text) == (("cells", "sheet"), "None here.")


@pytest.mark.parametrize("instructions, ok", [(6304, True), (6305, False)])
def test_the_largest_prompt_must_fit_the_context(tmp_path: Path, instructions: int, ok: bool) -> None:
    # The defaults reserve 1200 + 1000 + 4800 + 1000 + 2000 = 10,000 of the 16384 - 1024 - 256 = 15,104 the context
    # leaves: 5,104 more instruction tokens fit exactly, one more does not.
    config = local(tmp_path, f"[model]\ninstructions_max_tokens = {instructions}\n[answering]\nsql_think = false\n")
    if ok:
        assert load_run_settings(config).model.instructions_max_tokens == instructions
    else:
        with pytest.raises(ConfigError, match="15105 tokens.*over the 15104"):
            load_run_settings(config)


def test_the_packing_budgets_count_in_the_check(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="15105 tokens"):
        load_run_settings(local(tmp_path, "[packing]\nfollow_up_max_tokens = 7105\n"))


def test_the_run_settings_hold_every_section_and_hash_them_all(tmp_path: Path) -> None:
    base = load_run_settings(None)
    changed = [load_run_settings(local(tmp_path, text)) for text in (
        "[answering]\nmax_citations = 5\n", "[packing]\nmax_evidence_lines = 11\n", "[retrieval]\ntop_k = 19\n",
        "[readers]\nmax_json_depth = 63\n", "[tools]\ncatalogue_note_chars = 40\n", "[model]\nseed = 7\n")]

    prompts = {"system": "a" * 64, "answer": "b" * 64}
    assert changed[4].tools.catalogue_note_chars == 40
    assert len(base.run_hash(prompts)) == 64
    assert base.run_hash(prompts) == load_run_settings(None).run_hash(prompts)
    assert len({base.run_hash(prompts)} | {settings.run_hash(prompts) for settings in changed}) == 7
    # The prompt files count too (the owner's decision of 16.11.2026).
    assert base.run_hash(prompts | {"answer": "c" * 64}) != base.run_hash(prompts)


def test_the_calls_of_a_question_are_the_smaller_of_the_two_limits(tmp_path: Path) -> None:
    # 10 since #681 (the owner's yes of 20.11.2026): room for the agent's revisions before its fallback.
    assert load_run_settings(None).max_calls == 10
    assert load_run_settings(local(tmp_path, "[model]\nmax_calls = 4\n")).max_calls == 4
    assert load_run_settings(local(tmp_path, "[model]\nmax_calls = 6\n")).max_calls == 6


@pytest.mark.parametrize("name", ["agent", "plan_think", "trace"])
@pytest.mark.parametrize("value", ["1", '"true"', "0"])
def test_a_switch_of_the_agent_is_true_or_false(tmp_path: Path, name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=f"{name} must be true or false"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = {value}\n"))
    assert getattr(load_answering_settings(local(tmp_path, f"[answering]\n{name} = true\n")), name) is True


@pytest.mark.parametrize("name", ["answer_default_decimals", "fallback_reserve_calls", "fallback_reserve_tokens",
                                  "plan_revisions"])
def test_the_counts_of_the_agent_may_be_0_never_below(tmp_path: Path, name: str) -> None:
    assert getattr(load_answering_settings(local(tmp_path, f"[answering]\n{name} = 0\n")), name) == 0
    with pytest.raises(ConfigError, match=f"{name} must be 0 or more"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = -1\n"))


@pytest.mark.parametrize("name", ["select_max_sheets", "select_listing_max_tokens", "select_title_chars",
                                  "select_max_tokens", "plan_max_tokens", "answer_max_list_items",
                                  "plan_think_max_tokens"])
def test_the_limits_of_the_agent_are_above_0(tmp_path: Path, name: str) -> None:
    assert getattr(load_answering_settings(local(tmp_path, f"[answering]\n{name} = 1\n")), name) == 1
    with pytest.raises(ConfigError, match=f"{name} must be above 0"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = 0\n"))


@pytest.mark.parametrize("name", ["select_max_tokens", "plan_max_tokens", "fallback_reserve_tokens",
                                  "plan_think_max_tokens"])
def test_the_tokens_of_the_agent_are_at_most_those_of_a_question(tmp_path: Path, name: str) -> None:
    # A challenge rule: 12,000 generated tokens per question.
    assert getattr(load_answering_settings(local(tmp_path, f"[answering]\n{name} = 12000\n")), name) == 12000
    with pytest.raises(ConfigError, match=f"{name} must be at most 12000"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = 12001\n"))


@pytest.mark.parametrize("calls, ok", [(9, True), (10, False), (11, False)])
def test_the_calls_kept_for_the_fallback_leave_the_agent_one(tmp_path: Path, calls: int, ok: bool) -> None:
    # Review round 1 (20.11.2026): with all calls kept for the pack the agent could never run.
    # Without the agent the reserve takes nothing from a question.
    assert load_answering_settings(local(tmp_path, f"[answering]\nagent = false\nfallback_reserve_calls = {calls}\n")
                                   ).fallback_reserve_calls == calls
    config = local(tmp_path, f"[answering]\nagent = true\nfallback_reserve_calls = {calls}\n")
    if ok:
        assert load_answering_settings(config).fallback_reserve_calls == calls
    else:
        with pytest.raises(ConfigError, match="fallback_reserve_calls must be below max_calls_per_question"):
            load_answering_settings(config)


@pytest.mark.parametrize("line", ["plan_revisions = true", "plan_revisions = 1.5", "plan_think_max_tokens = true"])
def test_the_revisions_and_the_thinking_tokens_are_whole_numbers(tmp_path: Path, line: str) -> None:
    # B4 (#681, 20.11.2026): "true" is never a count or a limit.
    with pytest.raises(ConfigError, match="must be a whole number"):
        load_answering_settings(local(tmp_path, f"[answering]\n{line}\n"))


def test_a_misspelt_revision_setting_is_an_unknown_key(tmp_path: Path) -> None:
    # A guard (#681, 20.11.2026): an unknown key was refused before B4 too.
    with pytest.raises(ConfigError, match="unknown answering setting.*plan_retries"):
        load_answering_settings(local(tmp_path, "[answering]\nplan_retries = 2\n"))


@pytest.mark.parametrize("decimals, ok", [(6, True), (7, False)])
def test_the_default_decimals_are_at_most_those_a_plan_may_ask_for(tmp_path: Path, decimals: int, ok: bool) -> None:
    # Review round 1 (20.11.2026): [tools] plan_max_decimals bounds answer_default_decimals.
    config = local(tmp_path, f"[answering]\nanswer_default_decimals = {decimals}\n")
    if ok:
        assert load_run_settings(config).answering.answer_default_decimals == decimals
    else:
        with pytest.raises(ConfigError, match="answer_default_decimals must be at most plan_max_decimals"):
            load_run_settings(config)


def test_the_agent_s_prompts_count_in_the_settings_hash_only_with_the_agent(tmp_path: Path) -> None:
    # Review round 1 (20.11.2026): a run hashes only the prompts its active route can use.
    base = {"system": "a" * 64, "repair": "b" * 64}
    dsl = base | {"agent_system": "c" * 64, "select": "d" * 64, "plan": "e" * 64}
    sql = base | {"sql_system": "1" * 64, "sql_turn": "2" * 64}
    both = dsl | sql
    off = load_run_settings(local(tmp_path, "[answering]\nagent = false\n"))
    on_dsl = load_run_settings(local(tmp_path, "[answering]\nagent = true\nsql_agent = false\n"))
    on_sql = load_run_settings(local(tmp_path, "[answering]\nagent = true\nsql_agent = true\n"))

    assert off.prompt_hashes(both) == base
    assert on_dsl.prompt_hashes(both) == dsl
    assert on_sql.prompt_hashes(both) == sql
    assert off.run_hash(both) == off.run_hash(base) == off.run_hash(both | {"plan": "f" * 64})
    assert on_dsl.run_hash(both) != on_dsl.run_hash(both | {"plan": "f" * 64})
    assert on_sql.run_hash(both) != on_sql.run_hash(both | {"sql_turn": "9" * 64})


def test_the_sql_schema_budget_must_fit_the_context(tmp_path: Path) -> None:
    # 1200 + 1000 + schema + 1500 <= 16384 - 3072 - 256 = 13056 -> max schema = 9356 with default sql_think = true.
    fits = local(tmp_path, "[answering]\nsql_schema_max_tokens = 9356\n")
    assert load_run_settings(fits).answering.sql_schema_max_tokens == 9356
    with pytest.raises(ConfigError, match="sql_schema_max_tokens"):
        load_run_settings(local(tmp_path, "[answering]\nsql_schema_max_tokens = 9357\n"))
    # Without thinking: 16384 - 1024 - 256 = 15104 -> max schema = 11404.
    fits_no_think = local(tmp_path, "[answering]\nsql_think = false\nsql_schema_max_tokens = 11404\n")
    assert load_run_settings(fits_no_think).answering.sql_schema_max_tokens == 11404


def test_the_listing_of_the_agent_must_fit_the_context(tmp_path: Path) -> None:
    # The instructions, the question and the listing next to the select call's tokens and the margin:
    # 1200 + 1000 + listing <= 16384 - 200 - 256.
    fits = local(tmp_path, "[answering]\nselect_listing_max_tokens = 13728\n")
    assert load_run_settings(fits).answering.select_listing_max_tokens == 13728
    with pytest.raises(ConfigError, match="select_listing_max_tokens"):
        load_run_settings(local(tmp_path, "[answering]\nselect_listing_max_tokens = 13729\n"))


def test_the_run_settings_hold_the_tools_settings(tmp_path: Path) -> None:
    config = local(tmp_path, "[tools]\nerror_max_closest = 3\n")
    settings = load_run_settings(config)

    assert settings.tools == load_tool_settings(config) and settings.tools.error_max_closest == 3
    assert settings.run_hash({"a": "b"}) != load_run_settings(None).run_hash({"a": "b"})


def test_job_pins_go_to_the_model_settings() -> None:
    assert load_run_settings(None, {"name": "m:3b", "digest": "ab"}).model.name == "m:3b"


# The local settings of a cloud job (the owner's decision of 16.11.2026).
LOCAL = ('[paths]\ndata_dir = "C:/secret/data"\n[remote]\ncli = "c"\n[model]\nseed = 7\n'
         '[packing]\nevidence_max_tokens = 4000\nchars_per_token = 3.0\n'
         '[answering]\nrequest_kinds = ["cells"]\nunanswered_text = "None, said \\"x\\"."\n'
         '[retrieval]\nscan_on_miss = false\n[readers]\ntext_encodings = ["utf-8"]\n'
         '[tools]\nerror_max_closest = 3\n')


def test_only_the_answering_tables_and_the_tools_go_with_a_job(tmp_path: Path) -> None:
    # [tools] since #680 (the owner's yes of 20.11.2026): the agent's tools on the machine use the local limits.
    assert JOB_SECTIONS == ("answering", "packing", "retrieval", "readers", "tools")
    sections = local_sections(local(tmp_path, LOCAL))

    assert sections == {"packing": {"evidence_max_tokens": 4000, "chars_per_token": 3.0},
                        "answering": {"request_kinds": ["cells"], "unanswered_text": 'None, said "x".'},
                        "retrieval": {"scan_on_miss": False}, "readers": {"text_encodings": ["utf-8"]},
                        "tools": {"error_max_closest": 3}}
    assert local_sections(tmp_path / "absent.toml") == {}


def test_a_table_that_is_no_table_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"\[packing\] must be a table"):
        local_sections(local(tmp_path, "packing = 3\n"))


def test_the_tables_of_a_job_give_the_same_settings_through_the_same_loaders(tmp_path: Path) -> None:
    config = local(tmp_path, LOCAL)
    other = tmp_path / "job.toml"
    other.write_text(config_text(json.loads(json.dumps(local_sections(config)))), encoding="utf-8")

    there, here = load_run_settings(other, {"seed": 7}), load_run_settings(config)
    assert there == here and there.packing.evidence_max_tokens == 4000 and there.tools.error_max_closest == 3
    assert there.run_hash({"a": "b"}) == here.run_hash({"a": "b"})


@pytest.mark.parametrize("sections, word", [
    ({"paths": {"data_dir": "x"}}, "paths"),
    ({"remote": {}}, "remote"),
    ({"packing": 3}, "packing"),
    ({"packing": {"a b": 1}}, "a b"),
    ({"packing": {"x": {"y": 1}}}, "x"),
    ({"packing": {"x": [1, {"y": 1}]}}, "x"),
    ({"packing": {"x": float("nan")}}, "x"),
    ({"packing": {"x": None}}, "x"),
    (["packing"], "table"),
])
def test_tables_a_job_cannot_carry_are_an_error(sections: object, word: str) -> None:
    with pytest.raises(ConfigError, match=word):
        config_text(sections)


def test_an_invalid_value_from_a_job_fails_in_the_loaders(tmp_path: Path) -> None:
    path = tmp_path / "job.toml"
    path.write_text(config_text({"packing": {"evidence_max_tokens": 0}}), encoding="utf-8")

    with pytest.raises(ConfigError, match="evidence_max_tokens"):
        load_run_settings(path)


def test_sql_attach_upper_bound_and_value_bytes_lower_bound(tmp_path: Path) -> None:
    # F12 (22.11.2026): sql_max_attach_sources <= 9 (SQLite max 10 - 1) and sql_max_value_bytes >= 1024.
    ok_cfg = load_answering_settings(
        local(tmp_path, "[answering]\nsql_max_attach_sources = 9\nsql_max_value_bytes = 1024\n"),
    )
    assert ok_cfg.sql_max_attach_sources == 9 and ok_cfg.sql_max_value_bytes == 1024
    assert ok_cfg.sql_sample_max_cols == 12
    assert ok_cfg.sql_wide_table_cols == 28
    assert ok_cfg.sql_distinct_max_val_chars == 36
    assert ok_cfg.sql_schema_max_full_tables == 6
    assert ok_cfg.sql_expr_depth_limit == 100
    assert ok_cfg.sql_wkt_sniff_rows == 50
    with pytest.raises(ConfigError, match="sql_max_attach_sources must be at most 9"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_max_attach_sources = 10\n"))
    with pytest.raises(ConfigError, match="sql_max_value_bytes must be at least 1024"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_max_value_bytes = 512\n"))
    with pytest.raises(ConfigError, match="sql_join_min_overlap must be between 0 and 1"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_join_min_overlap = 1.5\n"))
    with pytest.raises(ConfigError, match="sql_rank_head_weight must be 0 or more"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_rank_head_weight = -0.1\n"))
    with pytest.raises(ConfigError, match="sql_rank_head_weight must be a finite number"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_rank_head_weight = true\n"))


def test_r008_config_exposes_all_linking_and_companion_settings(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_schema_max_full_cols == 12 and cfg.sql_schema_max_tables_per_source == 1
    assert cfg.sql_rank_bm25_k1 == 0.6 and cfg.sql_rank_bm25_b == 0.85
    assert cfg.sql_rank_head_weight == 3.0 and cfg.sql_rank_col_weight == 0.5 and cfg.sql_rank_val_weight == 0.5
    assert cfg.sql_rank_companion_weight == 0.5 and cfg.sql_rank_hit_weight == 1.0
    assert cfg.sql_rank_twin_diff_weight == 1.5 and cfg.sql_twin_col_jaccard == 0.8
    assert cfg.sql_twin_tie_margin == 0.05 and cfg.sql_twin_max_tied == 3
    assert cfg.sql_companion_max_tokens == 600 and cfg.sql_companion_max_excerpts == 4
    assert cfg.sql_companion_excerpt_chars == 350
    ov = load_answering_settings(
        local(tmp_path, "[answering]\nsql_companion_max_tokens = 0\nsql_schema_max_full_cols = 0\n"),
    )
    assert ov.sql_companion_max_tokens == 0 and ov.sql_schema_max_full_cols == 0


def test_r011_config_exposes_and_validates_sql_ifc_limits(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert (
        cfg.sql_ifc_max_entities,
        cfg.sql_ifc_max_properties,
        cfg.sql_ifc_max_quantities,
        cfg.sql_ifc_max_relations,
    ) == (200000, 500000, 500000, 500000)
    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_ifc_max_entities = 100\nsql_ifc_max_properties = 200\n"
        "sql_ifc_max_quantities = 300\nsql_ifc_max_relations = 400\n",
    ))
    assert (
        ov.sql_ifc_max_entities,
        ov.sql_ifc_max_properties,
        ov.sql_ifc_max_quantities,
        ov.sql_ifc_max_relations,
    ) == (100, 200, 300, 400)
    for key in ("sql_ifc_max_entities", "sql_ifc_max_properties", "sql_ifc_max_quantities", "sql_ifc_max_relations"):
        with pytest.raises(ConfigError, match=f"{key} must be above 0"):
            load_answering_settings(local(tmp_path, f"[answering]\n{key} = 0\n"))


def test_r008b_fix1_config_exposes_value_match_limits(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_value_match_scan_max_cols == 40
    assert cfg.sql_value_match_max_values == 64
    assert cfg.sql_value_match_max_val_chars == 80
    assert cfg.sql_value_match_max_cols == 6
    assert cfg.sql_value_match_max_samples == 6
    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_value_match_scan_max_cols = 0\nsql_value_match_max_cols = 0\n",
    ))
    assert ov.sql_value_match_scan_max_cols == 0 and ov.sql_value_match_max_cols == 0


def test_r009_config_exposes_multipart_budget_settings(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_multipart_max_parts == 4
    assert cfg.sql_multipart_min_calls_per_part == 1
    assert cfg.sql_multipart_max_calls_per_part == 3
    assert cfg.sql_multipart_synthesis_calls == 1
    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_multipart_max_parts = 3\nsql_multipart_synthesis_calls = 0\n",
    ))
    assert ov.sql_multipart_max_parts == 3 and ov.sql_multipart_synthesis_calls == 0


# The settings of the image descriptions (round 013, 23.11.2026) are a section of the run and of its hash.
def test_the_run_settings_hold_the_vision_settings_and_hash_them(tmp_path: Path) -> None:
    config = local(tmp_path, "[vision]\nmin_ocr_chars = 10\n")
    settings, base = load_run_settings(config), load_run_settings(None)

    assert settings.vision == load_vision_settings(config) and settings.vision.min_ocr_chars == 10
    assert base.vision == load_vision_settings(None)
    assert settings.run_hash({"a": "b"}) != base.run_hash({"a": "b"})
    assert load_run_settings(local(tmp_path, "[vision]\nenabled = false\n")).run_hash({"a": "b"}) != base.run_hash(
        {"a": "b"})


def test_another_vision_prompt_changes_the_run_hash() -> None:
    base = load_run_settings(None)
    other = replace(base, vision=replace(base.vision, prompt="Describe.", prompt_sha256="f" * 64))

    assert other.run_hash({"a": "b"}) != base.run_hash({"a": "b"})


def test_a_wrong_vision_setting_refuses_the_run_settings(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"\[vision\] max_calls_per_question must be at most 15"):
        load_run_settings(local(tmp_path, "[vision]\nmax_calls_per_question = 16\n"))
    with pytest.raises(ConfigError, match="unknown vision setting"):
        load_run_settings(local(tmp_path, "[vision]\nmax_call = 1\n"))


def test_r009b_defaults_enable_first_turn_thinking_by_owner_decision() -> None:
    cfg = load_answering_settings()
    assert cfg.sql_think is True
    assert cfg.sql_think_first_turn_only is True
    assert cfg.sql_think_max_tokens == 3072


def test_r010_config_exposes_document_passage_settings(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_doc_max_passages == 6
    assert cfg.sql_doc_max_passages_per_source == 3
    assert cfg.sql_doc_passage_max_chars == 600
    assert cfg.sql_doc_max_tokens == 1200
    assert cfg.sql_doc_max_source_bytes == 67108864
    assert cfg.sql_doc_max_text_chars == 500000
    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_doc_max_passages = 0\nsql_doc_max_tokens = 0\nsql_doc_max_passages_per_source = 0\n",
    ))
    assert (ov.sql_doc_max_passages, ov.sql_doc_max_tokens, ov.sql_doc_max_passages_per_source) == (0, 0, 0)


def test_r010b_config_exposes_sql_think_length_fallback_default_true(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_think_length_fallback is True
    assert cfg.sql_think_max_tokens == 3072
    ov = load_answering_settings(local(tmp_path, "[answering]\nsql_think_length_fallback = false\n"))
    assert ov.sql_think_length_fallback is False
    with pytest.raises(ConfigError, match="sql_think_length_fallback must be true or false"):
        load_answering_settings(local(tmp_path, '[answering]\nsql_think_length_fallback = "true"\n'))


def test_r016_config_exposes_sql_multipart_and_sql_doc_passages_default_true(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_multipart is True
    assert cfg.sql_doc_passages is True
    assert cfg.sql_think_max_tokens == 3072
    ov = load_answering_settings(
        local(tmp_path, "[answering]\nsql_multipart = false\nsql_doc_passages = false\n")
    )
    assert ov.sql_multipart is False
    assert ov.sql_doc_passages is False
    for key in ("sql_multipart", "sql_doc_passages"):
        with pytest.raises(ConfigError, match=f"{key} must be true or false"):
            load_answering_settings(local(tmp_path, f'[answering]\n{key} = "false"\n'))


def test_r017_config_force_close_and_think_sampling_defaults_and_validation(tmp_path: Path) -> None:
    d = load_answering_settings()
    assert d.sql_think_force_close is False
    assert d.sql_think_length_fallback is True
    assert d.sql_think_temperature == 0.0
    assert d.sql_think_top_p == 0.0
    assert d.sql_think_top_k == 0
    assert d.sql_multipart is True and d.sql_doc_passages is True

    ok = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_think_force_close = true\nsql_think_temperature = 0.6\n"
        "sql_think_top_p = 0.95\nsql_think_top_k = 20\n",
    ))
    assert ok.sql_think_force_close is True
    assert ok.sql_think_temperature == 0.6 and ok.sql_think_top_p == 0.95 and ok.sql_think_top_k == 20
    assert load_run_settings().run_hash({}) != load_run_settings(
        local(tmp_path, "[answering]\nsql_think_temperature = 0.6\n")
    ).run_hash({})

    with pytest.raises(ConfigError, match="sql_think_force_close must be true or false"):
        load_answering_settings(local(tmp_path, '[answering]\nsql_think_force_close = "true"\n'))
    with pytest.raises(ConfigError, match="sql_think_temperature must be 0 or more"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_think_temperature = -0.1\n"))
    with pytest.raises(ConfigError, match="sql_think_temperature must be a finite number"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_think_temperature = true\n"))
    with pytest.raises(ConfigError, match="sql_think_top_p must be between 0 and 1"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_think_top_p = 1.1\n"))
    with pytest.raises(ConfigError, match="sql_think_top_k must be 0 or more"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_think_top_k = -1\n"))
    with pytest.raises(ConfigError, match="sql_think_top_k must be a whole number"):
        load_answering_settings(local(tmp_path, "[answering]\nsql_think_top_k = true\n"))



@pytest.mark.parametrize("name", ["answer_check", "answer_check_soft", "sql_date_notes", "sql_source_ranking"])
@pytest.mark.parametrize("value", ["1", '"true"'])
def test_a_switch_of_the_answer_checks_is_true_or_false(tmp_path: Path, name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=rf"\[answering\] {name} must be true or false"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = {value}\n"))


@pytest.mark.parametrize("repairs, error", [(0, ""), (2, ""), (3, "must be at most 2"), (-1, "must be 0 or more")])
def test_the_repairs_of_the_answer_check_are_0_to_2(tmp_path: Path, repairs: int, error: str) -> None:
    config = local(tmp_path, f"[answering]\nanswer_check_repairs = {repairs}\n")
    if not error:
        assert load_answering_settings(config).answer_check_repairs == repairs
    else:
        with pytest.raises(ConfigError, match=rf"\[answering\] answer_check_repairs {error}"):
            load_answering_settings(config)


@pytest.mark.parametrize("line", ["answer_check_repairs = true", "answer_check_repairs = 1.5"])
def test_the_repairs_of_the_answer_check_are_a_whole_number(tmp_path: Path, line: str) -> None:
    with pytest.raises(ConfigError, match="answer_check_repairs must be a whole number"):
        load_answering_settings(local(tmp_path, f"[answering]\n{line}\n"))


@pytest.mark.parametrize("boost, error", [("0", ""), ("1.0", ""), ("1.01", "must be between 0 and 1"),
                                          ("-0.1", "must be between 0 and 1"), ('"0.5"', "must be a finite number")])
def test_the_source_rank_boost_is_a_ratio(tmp_path: Path, boost: str, error: str) -> None:
    config = local(tmp_path, f"[answering]\nsql_source_rank_boost = {boost}\n")
    if not error:
        assert load_answering_settings(config).sql_source_rank_boost == float(boost)
    else:
        with pytest.raises(ConfigError, match=rf"\[answering\] sql_source_rank_boost {error}"):
            load_answering_settings(config)


@pytest.mark.parametrize("lines, error", [(1, ""), (0, "must be above 0"), (-1, "must be above 0")])
def test_the_date_note_lines_are_above_0(tmp_path: Path, lines: int, error: str) -> None:
    config = local(tmp_path, f"[answering]\nsql_date_notes_max_lines = {lines}\n")
    if not error:
        assert load_answering_settings(config).sql_date_notes_max_lines == lines
    else:
        with pytest.raises(ConfigError, match=rf"\[answering\] sql_date_notes_max_lines {error}"):
            load_answering_settings(config)


def test_r019_answering_switches_defaults_and_validate_bool(tmp_path: Path) -> None:
    cfg = load_answering_settings()
    assert cfg.sql_html_tables is True
    assert cfg.sql_gtfs_trips is True
    assert cfg.sql_pdf_tables is True
    # The round 019 yes/no check is off by default (round 019b, 25.11.2026).
    assert cfg.pack_reject_bare_yes_no is False
    assert JOB_SECTIONS == ("answering", "packing", "retrieval", "readers", "tools")

    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\nsql_html_tables = false\nsql_gtfs_trips = false\n"
        "sql_pdf_tables = false\npack_reject_bare_yes_no = true\n",
    ))
    assert ov.sql_html_tables is False
    assert ov.sql_gtfs_trips is False
    assert ov.sql_pdf_tables is False
    assert ov.pack_reject_bare_yes_no is True

    for key in ("sql_html_tables", "sql_gtfs_trips", "sql_pdf_tables", "pack_reject_bare_yes_no"):
        with pytest.raises(ConfigError, match=f"{key} must be true or false"):
            load_answering_settings(local(tmp_path, f'[answering]\n{key} = "true"\n'))
        with pytest.raises(ConfigError, match=f"{key} must be true or false"):
            load_answering_settings(local(tmp_path, f"[answering]\n{key} = 1\n"))


def test_pkg_c_settings_defaults_overrides_and_run_hash(tmp_path: Path) -> None:
    defaults = load_answering_settings()
    assert (
        defaults.sql_long_tables,
        defaults.sql_long_table_views,
        defaults.sql_long_view_max_rows,
        defaults.sql_long_max_keys,
        defaults.sql_spatial_functions,
        defaults.sql_gtfs_indexes,
    ) == (True, True, 2000, 16, True, True)

    overridden = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_long_tables = false\n"
        "sql_long_table_views = false\n"
        "sql_long_view_max_rows = 0\n"
        "sql_long_max_keys = 64\n"
        "sql_spatial_functions = false\n"
        "sql_gtfs_indexes = false\n",
    ))
    assert (
        overridden.sql_long_tables,
        overridden.sql_long_table_views,
        overridden.sql_long_view_max_rows,
        overridden.sql_long_max_keys,
        overridden.sql_spatial_functions,
        overridden.sql_gtfs_indexes,
    ) == (False, False, 0, 64, False, False)

    base_hash = load_run_settings().run_hash({})
    for snippet in (
        "sql_long_tables = false",
        "sql_long_table_views = false",
        "sql_long_view_max_rows = 500",
        "sql_long_max_keys = 12",
        "sql_spatial_functions = false",
        "sql_gtfs_indexes = false",
    ):
        assert load_run_settings(local(tmp_path, f"[answering]\n{snippet}\n")).run_hash({}) != base_hash


@pytest.mark.parametrize("name", [
    "sql_long_tables", "sql_long_table_views", "sql_spatial_functions", "sql_gtfs_indexes",
])
@pytest.mark.parametrize("value", ["1", '"true"', "0"])
def test_pkg_c_switches_must_be_true_or_false(tmp_path: Path, name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=rf"\[answering\] {name} must be true or false"):
        load_answering_settings(local(tmp_path, f"[answering]\n{name} = {value}\n"))


@pytest.mark.parametrize("raw, error", [
    ("0", ""),
    ("2000", ""),
    ("-1", "must be 0 or more"),
    ("true", "must be a whole number"),
    ("1.5", "must be a whole number"),
])
def test_pkg_c_long_view_max_rows_is_a_nonnegative_count(tmp_path: Path, raw: str, error: str) -> None:
    cfg_path = local(tmp_path, f"[answering]\nsql_long_view_max_rows = {raw}\n")
    if not error:
        assert load_answering_settings(cfg_path).sql_long_view_max_rows == int(raw)
    else:
        with pytest.raises(ConfigError, match=rf"\[answering\] sql_long_view_max_rows {error}"):
            load_answering_settings(cfg_path)


@pytest.mark.parametrize("raw, error", [
    ("1", ""),
    ("64", ""),
    ("0", "must be above 0"),
    ("-1", "must be above 0"),
    ("65", "must be at most 64"),
    ("true", "must be a whole number"),
    ("2.5", "must be a whole number"),
])
def test_pkg_c_long_max_keys_is_1_to_64(tmp_path: Path, raw: str, error: str) -> None:
    cfg_path = local(tmp_path, f"[answering]\nsql_long_max_keys = {raw}\n")
    if not error:
        assert load_answering_settings(cfg_path).sql_long_max_keys == int(raw)
    else:
        with pytest.raises(ConfigError, match=rf"\[answering\] sql_long_max_keys {error}"):
            load_answering_settings(cfg_path)


def test_pkg_c_threshold_settings_defaults_bounds_hash_and_session_threading(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import SqlSession

    d = load_answering_settings()
    assert (
        d.sql_long_max_wide_cols,
        d.sql_long_max_eav_cols,
        d.sql_long_max_ent_cands,
        d.sql_long_year_min_ratio,
        d.sql_long_year_min_distinct,
        d.sql_long_eav_min_ratio,
        d.sql_long_eav_min_distinct,
        d.sql_spatial_max_seg_ops,
    ) == (48, 24, 12, 1.5, 0.85, 1.8, 0.9, 100000)

    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_long_max_wide_cols = 0\n"
        "sql_long_max_eav_cols = 256\n"
        "sql_long_max_ent_cands = 64\n"
        "sql_long_year_min_ratio = 2.0\n"
        "sql_long_year_min_distinct = 0.75\n"
        "sql_long_eav_min_ratio = 2.2\n"
        "sql_long_eav_min_distinct = 0.95\n"
        "sql_spatial_max_seg_ops = 5000000\n",
    ))
    assert (
        ov.sql_long_max_wide_cols,
        ov.sql_long_max_eav_cols,
        ov.sql_long_max_ent_cands,
        ov.sql_long_year_min_ratio,
        ov.sql_long_year_min_distinct,
        ov.sql_long_eav_min_ratio,
        ov.sql_long_eav_min_distinct,
        ov.sql_spatial_max_seg_ops,
    ) == (0, 256, 64, 2.0, 0.75, 2.2, 0.95, 5000000)

    base_hash = load_run_settings().run_hash({})
    for snippet in (
        "sql_long_max_wide_cols = 32",
        "sql_long_max_eav_cols = 16",
        "sql_long_max_ent_cands = 8",
        "sql_long_year_min_ratio = 1.6",
        "sql_long_year_min_distinct = 0.8",
        "sql_long_eav_min_ratio = 2.0",
        "sql_long_eav_min_distinct = 0.95",
        "sql_spatial_max_seg_ops = 50000",
    ):
        assert load_run_settings(local(tmp_path, f"[answering]\n{snippet}\n")).run_hash({}) != base_hash

    for bad_line, err_re in (
        ("sql_long_max_wide_cols = -1", r"sql_long_max_wide_cols must be 0 or more"),
        ("sql_long_max_wide_cols = 257", r"sql_long_max_wide_cols must be at most 256"),
        ("sql_long_max_eav_cols = -1", r"sql_long_max_eav_cols must be 0 or more"),
        ("sql_long_max_eav_cols = 257", r"sql_long_max_eav_cols must be at most 256"),
        ("sql_long_max_ent_cands = 0", r"sql_long_max_ent_cands must be above 0"),
        ("sql_long_max_ent_cands = 65", r"sql_long_max_ent_cands must be at most 64"),
        ("sql_long_year_min_ratio = -0.1", r"sql_long_year_min_ratio must be 0 or more"),
        ("sql_long_year_min_distinct = 1.1", r"sql_long_year_min_distinct must be between 0 and 1"),
        ("sql_long_eav_min_ratio = -0.1", r"sql_long_eav_min_ratio must be 0 or more"),
        ("sql_long_eav_min_distinct = -0.1", r"sql_long_eav_min_distinct must be between 0 and 1"),
        ("sql_spatial_max_seg_ops = 0", r"sql_spatial_max_seg_ops must be above 0"),
        ("sql_spatial_max_seg_ops = 5000001", r"sql_spatial_max_seg_ops must be at most 5000000"),
    ):
        with pytest.raises(ConfigError, match=err_re):
            load_answering_settings(local(tmp_path, f"[answering]\n{bad_line}\n"))

    with SqlSession(
        [],
        long_max_wide_cols=20,
        long_max_eav_cols=18,
        long_max_ent_cands=6,
        long_year_min_ratio=1.6,
        long_year_min_distinct=0.8,
        long_eav_min_ratio=2.0,
        long_eav_min_distinct=0.92,
        spatial_max_seg_ops=25000,
    ) as sess:
        assert sess.long_max_wide_cols == 20
        assert sess.long_max_eav_cols == 18
        assert sess.long_max_ent_cands == 6
        assert sess.long_year_min_ratio == 1.6
        assert sess.long_year_min_distinct == 0.8
        assert sess.long_eav_min_ratio == 2.0
        assert sess.long_eav_min_distinct == 0.92
        assert sess.spatial_max_seg_ops == 25000


def test_pkg_c3_settings_defaults_validation_comments_and_session_wiring(tmp_path: Path) -> None:
    from importlib import resources
    from genai_skopje.config import SETTINGS_FILE
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.engine import SqlSession

    d = load_answering_settings()
    assert (
        d.sql_long_eav_min_avg_keys,
        d.sql_long_eav_min_grid_fill,
        d.sql_long_eav_min_repeat_share,
        d.sql_spatial_cache_max_vertices,
        d.sql_spatial_geodesic_fine_pairs,
        d.sql_spatial_bare_proj_min_coord,
    ) == (2.0, 2.0 / 3.0, 0.5, 200000, 2500, 1000.0)

    ov = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_long_eav_min_avg_keys = 0.0\n"
        "sql_long_eav_min_grid_fill = 0.0\n"
        "sql_long_eav_min_repeat_share = 1.0\n"
        "sql_spatial_cache_max_vertices = 0\n"
        "sql_spatial_geodesic_fine_pairs = 0\n"
        "sql_spatial_bare_proj_min_coord = 0.0\n",
    ))
    assert (
        ov.sql_long_eav_min_avg_keys,
        ov.sql_long_eav_min_grid_fill,
        ov.sql_long_eav_min_repeat_share,
        ov.sql_spatial_cache_max_vertices,
        ov.sql_spatial_geodesic_fine_pairs,
        ov.sql_spatial_bare_proj_min_coord,
    ) == (0.0, 0.0, 1.0, 0, 0, 0.0)

    ov_max = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_spatial_cache_max_vertices = 10000000\n"
        "sql_spatial_geodesic_fine_pairs = 1000000\n"
        "sql_spatial_bare_proj_min_coord = 2500.5\n",
    ))
    assert (
        ov_max.sql_spatial_cache_max_vertices,
        ov_max.sql_spatial_geodesic_fine_pairs,
        ov_max.sql_spatial_bare_proj_min_coord,
    ) == (10000000, 1000000, 2500.5)

    base_hash = load_run_settings().run_hash({})
    for snippet in (
        "sql_long_eav_min_avg_keys = 3.0",
        "sql_long_eav_min_grid_fill = 0.75",
        "sql_long_eav_min_repeat_share = 0.6",
        "sql_spatial_cache_max_vertices = 50000",
        "sql_spatial_geodesic_fine_pairs = 500",
        "sql_spatial_bare_proj_min_coord = 500.0",
    ):
        assert load_run_settings(local(tmp_path, f"[answering]\n{snippet}\n")).run_hash({}) != base_hash

    for bad_line, err_re in (
        ("sql_long_eav_min_avg_keys = -0.1", r"sql_long_eav_min_avg_keys must be 0 or more"),
        ("sql_long_eav_min_avg_keys = true", r"sql_long_eav_min_avg_keys must be a finite number"),
        ("sql_long_eav_min_grid_fill = -0.01", r"sql_long_eav_min_grid_fill must be between 0 and 1"),
        ("sql_long_eav_min_grid_fill = 1.01", r"sql_long_eav_min_grid_fill must be between 0 and 1"),
        ("sql_long_eav_min_repeat_share = -0.1", r"sql_long_eav_min_repeat_share must be between 0 and 1"),
        ("sql_long_eav_min_repeat_share = 1.2", r"sql_long_eav_min_repeat_share must be between 0 and 1"),
        ("sql_spatial_cache_max_vertices = -1", r"sql_spatial_cache_max_vertices must be 0 or more"),
        ("sql_spatial_cache_max_vertices = 10000001", r"sql_spatial_cache_max_vertices must be at most 10000000"),
        ("sql_spatial_cache_max_vertices = true", r"sql_spatial_cache_max_vertices must be a whole number"),
        ("sql_spatial_cache_max_vertices = 1.5", r"sql_spatial_cache_max_vertices must be a whole number"),
        ("sql_spatial_geodesic_fine_pairs = -1", r"sql_spatial_geodesic_fine_pairs must be 0 or more"),
        ("sql_spatial_geodesic_fine_pairs = 1000001", r"sql_spatial_geodesic_fine_pairs must be at most 1000000"),
        ("sql_spatial_geodesic_fine_pairs = false", r"sql_spatial_geodesic_fine_pairs must be a whole number"),
        ("sql_spatial_bare_proj_min_coord = -1.0", r"sql_spatial_bare_proj_min_coord must be 0 or more"),
        ('sql_spatial_bare_proj_min_coord = "1000"', r"sql_spatial_bare_proj_min_coord must be a finite number"),
    ):
        with pytest.raises(ConfigError, match=err_re):
            load_answering_settings(local(tmp_path, f"[answering]\n{bad_line}\n"))

    # Verify every Package C setting in settings.toml has preceding `#` explanatory comments (Remark 1).
    toml_lines = (
        resources.files("genai_skopje.answering").joinpath(SETTINGS_FILE).read_text(encoding="utf-8").splitlines()
    )
    pkg_c_keys = (
        "sql_long_tables", "sql_long_table_views", "sql_long_view_max_rows", "sql_long_max_keys",
        "sql_long_max_wide_cols", "sql_long_max_eav_cols", "sql_long_max_ent_cands",
        "sql_long_year_min_ratio", "sql_long_year_min_distinct", "sql_long_eav_min_ratio",
        "sql_long_eav_min_distinct", "sql_long_eav_min_avg_keys", "sql_long_eav_min_grid_fill",
        "sql_long_eav_min_repeat_share", "sql_spatial_functions", "sql_spatial_max_seg_ops",
        "sql_spatial_cache_max_vertices", "sql_spatial_geodesic_fine_pairs",
        "sql_spatial_bare_proj_min_coord", "sql_gtfs_indexes",
    )
    first_idx = next(i for i, ln in enumerate(toml_lines) if ln.startswith("sql_long_tables ="))
    pkg_c_block = toml_lines[max(0, first_idx - 3):]
    comment_lines = [ln for ln in pkg_c_block if ln.lstrip().startswith("#")]
    assert len(comment_lines) >= 8
    for key in pkg_c_keys:
        k_idx = next(i for i, ln in enumerate(toml_lines) if ln.startswith(f"{key} ="))
        assert k_idx > 0 and toml_lines[k_idx - 1].lstrip().startswith("#"), (
            f"Expected explanatory '#' comment immediately preceding {key} in settings.toml"
        )

    pack_cfg = load_packing_settings()
    with SqlSession(
        [],
        long_eav_min_avg_keys=2.5,
        long_eav_min_grid_fill=0.7,
        long_eav_min_repeat_share=0.6,
        spatial_cache_max_vertices=50000,
        spatial_geodesic_fine_pairs=1000,
        spatial_bare_proj_min_coord=800.0,
        schema_max_tokens=3200,
        schema_full_budget_share=0.5,
        packing=pack_cfg,
    ) as sess:
        assert sess.long_eav_min_avg_keys == 2.5
        assert sess.long_eav_min_grid_fill == 0.7
        assert sess.long_eav_min_repeat_share == 0.6
        assert sess.spatial_cache_max_vertices == 50000
        assert sess.spatial_geodesic_fine_pairs == 1000
        assert sess.spatial_bare_proj_min_coord == 800.0
        assert sess.schema_max_tokens == 3200
        assert sess.schema_full_budget_share == 0.5
        assert sess.packing == pack_cfg

    import ast
    import inspect
    import genai_skopje.sql.agent as sql_agent_mod

    agent_tree = ast.parse(inspect.getsource(sql_agent_mod))
    session_calls = [
        node for node in ast.walk(agent_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "SqlSession"
    ]
    assert session_calls, "Expected SqlSession(...) call in genai_skopje.sql.agent"
    kw_map = {kw.arg: ast.unparse(kw.value) for kw in session_calls[0].keywords if kw.arg is not None}
    assert kw_map.get("schema_full_budget_share") == "answering.sql_schema_full_budget_share"


def test_pkg_d3_settings_defaults_bounds_comments_and_run_hash(tmp_path: Path) -> None:
    from importlib import resources
    from genai_skopje.config import SETTINGS_FILE

    d = load_answering_settings()
    assert (
        d.sql_shape_notes,
        d.sql_shape_notes_max_chars,
        d.sql_shape_notes_max_lines,
        d.sql_shape_notes_max_tokens,
        d.sql_shape_notes_sample_rows,
        d.sql_shape_notes_max_tables,
        d.sql_shape_notes_max_code_values,
        d.sql_shape_notes_total_tol,
        d.sql_shape_notes_vm_steps,
        d.sql_shape_notes_total_vm_steps,
        d.sql_shape_notes_max_queries,
        d.sql_shape_notes_probe_rows,
        d.sql_shape_notes_total_max_group_rows,
        d.sql_shape_notes_total_col_min_share,
        d.sql_shape_notes_text_num_min_share,
        d.sql_shape_notes_text_clean_min_share,
        d.sql_shape_notes_active_null_min_share,
        d.sql_shape_notes_m2o_max_distinct_share,
    ) == (
        False, 1400, 16, 400, 2000, 6, 12, 0.01, 100000000, 250000000,
        64, 25000, 200, 0.95, 0.70, 0.95, 0.80, 0.80,
    )

    ov_low = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_shape_notes = false\n"
        "sql_shape_notes_max_chars = 0\n"
        "sql_shape_notes_max_lines = 1\n"
        "sql_shape_notes_max_tokens = 0\n"
        "sql_shape_notes_sample_rows = 1\n"
        "sql_shape_notes_max_tables = 1\n"
        "sql_shape_notes_max_code_values = 2\n"
        "sql_shape_notes_total_tol = 0.0\n"
        "sql_shape_notes_vm_steps = 1000\n"
        "sql_shape_notes_total_vm_steps = 1000\n"
        "sql_shape_notes_max_queries = 1\n"
        "sql_shape_notes_probe_rows = 100\n"
        "sql_shape_notes_total_max_group_rows = 3\n"
        "sql_shape_notes_total_col_min_share = 0.0\n"
        "sql_shape_notes_text_num_min_share = 0.0\n"
        "sql_shape_notes_text_clean_min_share = 0.0\n"
        "sql_shape_notes_active_null_min_share = 0.0\n"
        "sql_shape_notes_m2o_max_distinct_share = 0.0\n",
    ))
    assert (
        ov_low.sql_shape_notes,
        ov_low.sql_shape_notes_max_chars,
        ov_low.sql_shape_notes_max_lines,
        ov_low.sql_shape_notes_max_tokens,
        ov_low.sql_shape_notes_sample_rows,
        ov_low.sql_shape_notes_max_tables,
        ov_low.sql_shape_notes_max_code_values,
        ov_low.sql_shape_notes_total_tol,
        ov_low.sql_shape_notes_vm_steps,
        ov_low.sql_shape_notes_total_vm_steps,
        ov_low.sql_shape_notes_max_queries,
        ov_low.sql_shape_notes_probe_rows,
        ov_low.sql_shape_notes_total_max_group_rows,
        ov_low.sql_shape_notes_total_col_min_share,
        ov_low.sql_shape_notes_text_num_min_share,
        ov_low.sql_shape_notes_text_clean_min_share,
        ov_low.sql_shape_notes_active_null_min_share,
        ov_low.sql_shape_notes_m2o_max_distinct_share,
    ) == (False, 0, 1, 0, 1, 1, 2, 0.0, 1000, 1000, 1, 100, 3, 0.0, 0.0, 0.0, 0.0, 0.0)

    ov_high = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_shape_notes = true\n"
        "sql_shape_notes_max_chars = 8000\n"
        "sql_shape_notes_max_lines = 64\n"
        "sql_shape_notes_max_tokens = 2000\n"
        "sql_shape_notes_sample_rows = 20000\n"
        "sql_shape_notes_max_tables = 24\n"
        "sql_shape_notes_max_code_values = 32\n"
        "sql_shape_notes_total_tol = 1.0\n"
        "sql_shape_notes_vm_steps = 250000000\n"
        "sql_shape_notes_total_vm_steps = 1000000000\n"
        "sql_shape_notes_max_queries = 500\n"
        "sql_shape_notes_probe_rows = 500000\n"
        "sql_shape_notes_total_max_group_rows = 5000\n"
        "sql_shape_notes_total_col_min_share = 1.0\n"
        "sql_shape_notes_text_num_min_share = 1.0\n"
        "sql_shape_notes_text_clean_min_share = 1.0\n"
        "sql_shape_notes_active_null_min_share = 1.0\n"
        "sql_shape_notes_m2o_max_distinct_share = 1.0\n",
    ))
    assert (
        ov_high.sql_shape_notes,
        ov_high.sql_shape_notes_max_chars,
        ov_high.sql_shape_notes_max_lines,
        ov_high.sql_shape_notes_max_tokens,
        ov_high.sql_shape_notes_sample_rows,
        ov_high.sql_shape_notes_max_tables,
        ov_high.sql_shape_notes_max_code_values,
        ov_high.sql_shape_notes_total_tol,
        ov_high.sql_shape_notes_vm_steps,
        ov_high.sql_shape_notes_total_vm_steps,
        ov_high.sql_shape_notes_max_queries,
        ov_high.sql_shape_notes_probe_rows,
        ov_high.sql_shape_notes_total_max_group_rows,
        ov_high.sql_shape_notes_total_col_min_share,
        ov_high.sql_shape_notes_text_num_min_share,
        ov_high.sql_shape_notes_text_clean_min_share,
        ov_high.sql_shape_notes_active_null_min_share,
        ov_high.sql_shape_notes_m2o_max_distinct_share,
    ) == (True, 8000, 64, 2000, 20000, 24, 32, 1.0, 250000000, 1000000000, 500, 500000, 5000, 1.0, 1.0, 1.0, 1.0, 1.0)

    base_hash = load_run_settings().run_hash({})
    for snippet in (
        "sql_shape_notes = true",
        "sql_shape_notes_max_chars = 1200",
        "sql_shape_notes_max_lines = 12",
        "sql_shape_notes_max_tokens = 300",
        "sql_shape_notes_sample_rows = 1000",
        "sql_shape_notes_max_tables = 4",
        "sql_shape_notes_max_code_values = 8",
        "sql_shape_notes_total_tol = 0.02",
        "sql_shape_notes_vm_steps = 100000",
        "sql_shape_notes_total_vm_steps = 500000",
        "sql_shape_notes_max_queries = 32",
        "sql_shape_notes_probe_rows = 10000",
        "sql_shape_notes_total_max_group_rows = 100",
        "sql_shape_notes_total_col_min_share = 0.9",
        "sql_shape_notes_text_num_min_share = 0.6",
        "sql_shape_notes_text_clean_min_share = 0.9",
        "sql_shape_notes_active_null_min_share = 0.75",
        "sql_shape_notes_m2o_max_distinct_share = 0.7",
    ):
        assert load_run_settings(local(tmp_path, f"[answering]\n{snippet}\n")).run_hash({}) != base_hash

    for bad_line, err_re in (
        ('sql_shape_notes = "true"', r"sql_shape_notes must be true or false"),
        ("sql_shape_notes = 1", r"sql_shape_notes must be true or false"),
        ("sql_shape_notes_max_chars = -1", r"sql_shape_notes_max_chars must be 0 or more"),
        ("sql_shape_notes_max_chars = 8001", r"sql_shape_notes_max_chars must be at most 8000"),
        ("sql_shape_notes_max_chars = true", r"sql_shape_notes_max_chars must be a whole number"),
        ("sql_shape_notes_max_lines = 0", r"sql_shape_notes_max_lines must be above 0"),
        ("sql_shape_notes_max_lines = 65", r"sql_shape_notes_max_lines must be at most 64"),
        ("sql_shape_notes_max_tokens = -1", r"sql_shape_notes_max_tokens must be 0 or more"),
        ("sql_shape_notes_max_tokens = 2001", r"sql_shape_notes_max_tokens must be at most 2000"),
        ("sql_shape_notes_sample_rows = 0", r"sql_shape_notes_sample_rows must be above 0"),
        ("sql_shape_notes_sample_rows = 20001", r"sql_shape_notes_sample_rows must be at most 20000"),
        ("sql_shape_notes_max_tables = 0", r"sql_shape_notes_max_tables must be above 0"),
        ("sql_shape_notes_max_tables = 25", r"sql_shape_notes_max_tables must be at most 24"),
        ("sql_shape_notes_max_code_values = 1", r"sql_shape_notes_max_code_values must be at least 2"),
        ("sql_shape_notes_max_code_values = 33", r"sql_shape_notes_max_code_values must be at most 32"),
        ("sql_shape_notes_total_tol = -0.01", r"sql_shape_notes_total_tol must be between 0 and 1"),
        ("sql_shape_notes_total_tol = 1.01", r"sql_shape_notes_total_tol must be between 0 and 1"),
        ("sql_shape_notes_total_tol = true", r"sql_shape_notes_total_tol must be a finite number"),
        ("sql_shape_notes_vm_steps = 999", r"sql_shape_notes_vm_steps must be at least 1000"),
        ("sql_shape_notes_vm_steps = 250000001", r"sql_shape_notes_vm_steps must be at most 250000000"),
        ("sql_shape_notes_total_vm_steps = 999", r"sql_shape_notes_total_vm_steps must be at least 1000"),
        (
            "sql_shape_notes_total_vm_steps = 1000000001",
            r"sql_shape_notes_total_vm_steps must be at most 1000000000",
        ),
        ("sql_shape_notes_max_queries = 0", r"sql_shape_notes_max_queries must be above 0"),
        ("sql_shape_notes_max_queries = 501", r"sql_shape_notes_max_queries must be at most 500"),
        ("sql_shape_notes_probe_rows = 99", r"sql_shape_notes_probe_rows must be at least 100"),
        ("sql_shape_notes_probe_rows = 500001", r"sql_shape_notes_probe_rows must be at most 500000"),
        ("sql_shape_notes_total_max_group_rows = 2", r"sql_shape_notes_total_max_group_rows must be at least 3"),
        ("sql_shape_notes_total_max_group_rows = 5001", r"sql_shape_notes_total_max_group_rows must be at most 5000"),
        (
            "sql_shape_notes_total_col_min_share = -0.1",
            r"sql_shape_notes_total_col_min_share must be between 0 and 1",
        ),
        (
            "sql_shape_notes_total_col_min_share = 1.1",
            r"sql_shape_notes_total_col_min_share must be between 0 and 1",
        ),
        (
            "sql_shape_notes_text_num_min_share = 1.1",
            r"sql_shape_notes_text_num_min_share must be between 0 and 1",
        ),
        (
            "sql_shape_notes_text_clean_min_share = -0.1",
            r"sql_shape_notes_text_clean_min_share must be between 0 and 1",
        ),
        (
            "sql_shape_notes_active_null_min_share = 1.1",
            r"sql_shape_notes_active_null_min_share must be between 0 and 1",
        ),
        (
            "sql_shape_notes_m2o_max_distinct_share = 1.1",
            r"sql_shape_notes_m2o_max_distinct_share must be between 0 and 1",
        ),
    ):
        with pytest.raises(ConfigError, match=err_re):
            load_answering_settings(local(tmp_path, f"[answering]\n{bad_line}\n"))

    toml_lines = (
        resources.files("genai_skopje.answering").joinpath(SETTINGS_FILE).read_text(encoding="utf-8").splitlines()
    )
    for key in (
        "sql_shape_notes", "sql_shape_notes_max_chars", "sql_shape_notes_max_lines",
        "sql_shape_notes_max_tokens", "sql_shape_notes_sample_rows", "sql_shape_notes_max_tables",
        "sql_shape_notes_max_code_values", "sql_shape_notes_total_tol", "sql_shape_notes_vm_steps",
        "sql_shape_notes_total_vm_steps",
        "sql_shape_notes_max_queries", "sql_shape_notes_probe_rows", "sql_shape_notes_total_max_group_rows",
        "sql_shape_notes_total_col_min_share", "sql_shape_notes_text_num_min_share",
        "sql_shape_notes_text_clean_min_share", "sql_shape_notes_active_null_min_share",
        "sql_shape_notes_m2o_max_distinct_share",
    ):
        k_idx = next(i for i, ln in enumerate(toml_lines) if ln.startswith(f"{key} ="))
        assert k_idx > 0 and toml_lines[k_idx - 1].lstrip().startswith("#")


def test_pkg_d4_settings_defaults_bounds_comments_and_run_hash(tmp_path: Path) -> None:
    from importlib import resources
    from genai_skopje.config import SETTINGS_FILE

    d = load_answering_settings()
    assert (d.sql_plan_execute, d.sql_plan_answer_only, d.sql_plan_max_parts) == (False, True, 6)

    ov_low = load_answering_settings(local(
        tmp_path,
        "[answering]\n"
        "sql_understand = true\n"
        "sql_plan_execute = true\n"
        "sql_plan_answer_only = false\n"
        "sql_plan_max_parts = 1\n",
    ))
    assert (ov_low.sql_plan_execute, ov_low.sql_plan_answer_only, ov_low.sql_plan_max_parts) == (True, False, 1)

    ov_high = load_answering_settings(local(tmp_path, "[answering]\nsql_plan_max_parts = 16\n"))
    assert ov_high.sql_plan_max_parts == 16

    base_hash = load_run_settings().run_hash({})
    understand_hash = load_run_settings(local(tmp_path, "[answering]\nsql_understand = true\n")).run_hash({})
    assert load_run_settings(
        local(tmp_path, "[answering]\nsql_understand = true\nsql_plan_execute = true\n"),
    ).run_hash({}) != understand_hash
    for snippet in (
        "sql_plan_answer_only = false",
        "sql_plan_max_parts = 4",
    ):
        assert load_run_settings(local(tmp_path, f"[answering]\n{snippet}\n")).run_hash({}) != base_hash

    for bad_line, err_re in (
        ("sql_plan_execute = true", r"sql_plan_execute requires sql_understand = true"),
        (
            "sql_understand = true\nagent = false\nsql_plan_execute = true",
            r"sql_plan_execute requires sql_understand = true",
        ),
        (
            "sql_understand = true\nsql_agent = false\nsql_plan_execute = true",
            r"sql_plan_execute requires sql_understand = true",
        ),
        ('sql_plan_execute = "true"', r"sql_plan_execute must be true or false"),
        ("sql_plan_execute = 1", r"sql_plan_execute must be true or false"),
        ('sql_plan_answer_only = "false"', r"sql_plan_answer_only must be true or false"),
        ("sql_plan_answer_only = 0", r"sql_plan_answer_only must be true or false"),
        ("sql_plan_max_parts = 0", r"sql_plan_max_parts must be above 0"),
        ("sql_plan_max_parts = -1", r"sql_plan_max_parts must be above 0"),
        ("sql_plan_max_parts = 17", r"sql_plan_max_parts must be at most 16"),
        ("sql_plan_max_parts = true", r"sql_plan_max_parts must be a whole number"),
        ("sql_plan_max_parts = 1.5", r"sql_plan_max_parts must be a whole number"),
        ('sql_plan_max_parts = "6"', r"sql_plan_max_parts must be a whole number"),
    ):
        with pytest.raises(ConfigError, match=err_re):
            load_answering_settings(local(tmp_path, f"[answering]\n{bad_line}\n"))

    toml_lines = (
        resources.files("genai_skopje.answering").joinpath(SETTINGS_FILE).read_text(encoding="utf-8").splitlines()
    )
    for key in ("sql_plan_execute", "sql_plan_answer_only", "sql_plan_max_parts"):
        k_idx = next(i for i, ln in enumerate(toml_lines) if ln.startswith(f"{key} ="))
        assert k_idx > 0 and toml_lines[k_idx - 1].lstrip().startswith("#")
# Package B2 (27.11.2026), part 4c: the "Expected answer" line names every part a question asks for.

def test_expected_answer_parts_is_on_by_default_and_true_or_false(tmp_path: Path) -> None:
    assert load_answering_settings().expected_answer_parts is True
    off = load_answering_settings(local(tmp_path, "[answering]\nexpected_answer_parts = false\n"))
    assert off.expected_answer_parts is False
    for value in ("1", '"true"'):
        with pytest.raises(ConfigError, match=r"\[answering\] expected_answer_parts must be true or false"):
            load_answering_settings(local(tmp_path, f"[answering]\nexpected_answer_parts = {value}\n"))


# Package B2, part 3: a share of exactly 100 % or 0 % is marked; the words are settings.

def test_the_share_words_are_lists_of_text_and_point_alone_is_no_unbounded_word(tmp_path: Path) -> None:
    settings = load_answering_settings()
    assert "point" not in settings.answer_check_share_unbounded_words
    assert "percentage points" in settings.answer_check_share_unbounded_words
    local_words = load_answering_settings(local(tmp_path, '[answering]\nanswer_check_share_words = [" Ratio "]\n'))
    assert local_words.answer_check_share_words == ("ratio",)
    for name in ("answer_check_share_words", "answer_check_share_unbounded_words"):
        for value in ('"share"', '[""]', "[1]"):
            with pytest.raises(ConfigError, match=rf"\[answering\] {name} must be a list of non-empty strings"):
                load_answering_settings(local(tmp_path, f"[answering]\n{name} = {value}\n"))


# Package B2, the approach after review 3 (decision of 27.11.2026): a part of a question starts only at a question word
# of the setting expected_answer_part_words.

PART_WORDS = ("what", "which", "who", "whose", "when", "where", "how many", "how much", "by how much",
              "to what extent")


def test_the_part_words_are_a_list_of_text(tmp_path: Path) -> None:
    assert load_answering_settings().expected_answer_part_words == PART_WORDS
    local_words = load_answering_settings(local(tmp_path, '[answering]\nexpected_answer_part_words = [" Whom "]\n'))
    assert local_words.expected_answer_part_words == ("whom",)
    none = load_answering_settings(local(tmp_path, "[answering]\nexpected_answer_part_words = []\n"))
    assert none.expected_answer_part_words == ()
    for value in ('"what"', '[""]', "[1]"):
        with pytest.raises(ConfigError, match=r"\[answering\] expected_answer_part_words must be a list of non-empty"):
            load_answering_settings(local(tmp_path, f"[answering]\nexpected_answer_part_words = {value}\n"))


def test_the_form_words_and_nouns_of_a_request_are_no_settings(tmp_path: Path) -> None:
    for name in ("expected_answer_form_words", "expected_answer_form_nouns"):
        with pytest.raises(ConfigError, match=rf"unknown answering setting.*{name}"):
            load_answering_settings(local(tmp_path, f'[answering]\n{name} = ["only"]\n'))


def test_the_linked_family_is_off_by_default_and_has_its_flag_with_the_families() -> None:
    from genai_skopje.answering.config import FAMILY_FLAGS, families_on

    defaults = load_answering_settings()
    assert FAMILY_FLAGS[0] == "family_gtfs" and "family_linked" in FAMILY_FLAGS and not defaults.family_linked
    assert not families_on(defaults) and families_on(replace(defaults, family_linked=True))
    assert (defaults.linked_ask, defaults.linked_ask_max_tokens, defaults.linked_ask_attempts,
            defaults.linked_max_requests) == (True, 600, 2, 4)
    assert defaults.linked_documents_max_chars == 200000


@pytest.mark.parametrize("text, error", [
    ("family_linked = 1", r"family_linked must be true or false"),
    ("linked_ask = \"yes\"", r"linked_ask must be true or false"),
    ("linked_ask_max_tokens = 12001", r"linked_ask_max_tokens must be at most 12000"),
    ("linked_ask_max_tokens = 0", r"linked_ask_max_tokens must be above 0"),
    ("linked_ask_attempts = 4", r"linked_ask_attempts must be at most 3"),
    ("linked_max_requests = 9", r"linked_max_requests must be at most 8"),
    ("linked_max_rows = -1", r"linked_max_rows must be above 0"),
    ("linked_documents_max_chars = 0", r"linked_documents_max_chars must be above 0"),
])
def test_the_linked_settings_are_checked(tmp_path: Path, text: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        load_answering_settings(local(tmp_path, f"[answering]\n{text}\n"))
    assert load_answering_settings(local(tmp_path, "[answering]\nlinked_ask_max_tokens = 12000\nlinked_max_requests = 8\n"
                                         "linked_ask_attempts = 3\nfamily_linked = true\n")).family_linked


def test_the_hashes_hold_the_linked_settings_and_prompts_only_with_the_family_on() -> None:
    from genai_skopje.answering.prompts import LINKED_PROMPTS, load_prompts

    settings, prompts = load_run_settings(), load_prompts()
    base = settings.run_hash(prompts.hashes)

    def changed(**values: object):
        return replace(settings, answering=replace(settings.answering, **values))

    # Off: no linked_ setting and no linked prompt is part of the hash or of the prompt hashes.
    assert changed(linked_max_rows=5, linked_ask_max_tokens=100).run_hash(prompts.hashes) == base
    assert not set(LINKED_PROMPTS) & set(settings.prompt_hashes(prompts.hashes))
    # On: they are, and a change of one changes the hash.
    on = changed(family_linked=True)
    assert set(LINKED_PROMPTS) <= set(on.prompt_hashes(prompts.hashes)) and on.run_hash(prompts.hashes) != base
    assert replace(on, answering=replace(on.answering, linked_max_rows=5)).run_hash(prompts.hashes) != on.run_hash(
        prompts.hashes)
    # Without the request call its prompts are not used, so they are left out.
    quiet = replace(on, answering=replace(on.answering, linked_ask=False))
    assert not set(LINKED_PROMPTS) & set(quiet.prompt_hashes(prompts.hashes))
    # The GTFS family on and the linked one off: the linked settings are not part of the hash.
    gtfs = changed(family_gtfs=True)
    assert replace(gtfs, answering=replace(gtfs.answering, linked_max_rows=5)).run_hash(prompts.hashes) == gtfs.run_hash(
        prompts.hashes)


def test_the_hash_with_only_the_gtfs_family_on_is_the_hash_before_the_linked_family_existed() -> None:
    from dataclasses import asdict

    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.budget import settings_hash

    settings, prompts = load_run_settings(), load_prompts()
    gtfs = replace(settings, answering=replace(settings.answering, family_gtfs=True, family_linked=False))
    # (every other provider is off too: its flag and settings are left out as well)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    before = {name: value for name, value in asdict(gtfs.answering).items()
              if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
              and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert "family_gtfs" in before
    expected = settings_hash({"model": gtfs.model, "answering": before, "packing": gtfs.packing,
                              "retrieval": gtfs.retrieval, "readers": gtfs.readers, "tools": gtfs.tools,
                              "prompts": gtfs.prompt_hashes(prompts.hashes), "vision": gtfs.vision})
    assert gtfs.run_hash(prompts.hashes) == expected
    # The linked family only: the flag of the GTFS family is left out the same way.
    linked = replace(settings, answering=replace(settings.answering, family_gtfs=False, family_linked=True))
    twin = replace(linked, answering=replace(linked.answering, family_gtfs=True))
    assert linked.run_hash(prompts.hashes) != twin.run_hash(prompts.hashes)


def test_the_need_of_the_value_guard_is_in_the_hash_only_when_it_is_all() -> None:
    from dataclasses import asdict

    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.budget import settings_hash

    settings, prompts = load_run_settings(), load_prompts()
    assert settings.answering.family_value_guard_need == "any"
    gtfs = replace(settings, answering=replace(settings.answering, family_gtfs=True))
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    before = {name: value for name, value in asdict(gtfs.answering).items()
              if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
              and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    expected = settings_hash({"model": gtfs.model, "answering": before, "packing": gtfs.packing,
                              "retrieval": gtfs.retrieval, "readers": gtfs.readers, "tools": gtfs.tools,
                              "prompts": gtfs.prompt_hashes(prompts.hashes), "vision": gtfs.vision})
    assert gtfs.run_hash(prompts.hashes) == expected
    needing = replace(gtfs, answering=replace(gtfs.answering, family_value_guard_need="all"))
    assert needing.run_hash(prompts.hashes) != expected


@pytest.mark.parametrize("line, ok", [
    ("family_max_calls = 7", True), ("family_max_calls = 8", False), ("family_parts_max = 1", True),
    ("family_parts_max = 0", False), ("family_kinds_per_part = 0", False), ("family_part_facts = 0", False),
    ("family_part_max_tokens = 12000", True), ("family_part_max_tokens = 12001", False),
    ("family_kinds_max_tokens = 12001", False), ("family_stop_words = []", True),
    ("family_stop_words = [\"A\", \"a\", \"The\"]", True), ("family_stop_words = [\"\"]", False),
    ("family_abbreviations = [3]", False), ("family_no_facts_note = \"  \"", False),
    ("family_sure_extra = 0", False), ('family_no_facts_answer = " "', False), ("family_empty_retry_kinds = 0", False),
    ("family_evidence_fallback_facts = 0", False), ("family_guide_sentences = 0", False), ('family_value_guard_mode = "append"', True), ('family_value_guard_mode = "value"', True),
    ("family_value_guard_skip_numbered = true", True), ("family_value_guard_skip_numbered = 1", False),
    ('family_value_guard_mode = "other"', False), ('family_value_guard_need = "all"', True),
    ('family_value_guard_need = "any"', True), ('family_value_guard_need = "some"', False), ("family_part_pool = 0", False), ('family_irregular_plurals = [""]', False),
    ("family_guide_sentence_chars = 0", False), ("family_kinds_call_when_sure = false", True),
])
def test_the_settings_of_the_skeleton_v2_are_checked(tmp_path: Path, line: str, ok: bool) -> None:
    path = local(tmp_path, f"[answering]\n{line}\n")
    if ok:
        assert load_answering_settings(path) is not None
    else:
        with pytest.raises(ConfigError):
            load_answering_settings(path)


def test_a_stop_word_list_is_kept_in_lower_case_once_each(tmp_path: Path) -> None:
    settings = load_answering_settings(local(tmp_path, "[answering]\nfamily_stop_words = [\"A\", \"a\", \" The \"]\n"))
    assert settings.family_stop_words == ("a", "the")


def test_the_noise_words_of_the_gtfs_menu_are_a_setting_checked_like_the_other_word_lists(tmp_path: Path) -> None:
    settings = load_answering_settings(None)
    assert "rows" in settings.gtfs_menu_noise_words and "the" in settings.gtfs_menu_noise_words
    changed = load_answering_settings(local(tmp_path, '[answering]\ngtfs_menu_noise_words = ["Only", "only"]\n'))
    assert changed.gtfs_menu_noise_words == ("only",)
    with pytest.raises(ConfigError):
        load_answering_settings(local(tmp_path, '[answering]\ngtfs_menu_noise_words = [""]\n'))


def test_the_noise_words_of_the_gtfs_menu_change_the_run_hash_only_with_the_family_on(tmp_path: Path) -> None:
    other = '[answering]\ngtfs_menu_noise_words = ["only"]\n'
    off = load_run_settings(local(tmp_path, other))
    assert off.run_hash({}) == load_run_settings(None).run_hash({})
    on_text = "[answering]\nfamily_gtfs = true\n"
    on = load_run_settings(local(tmp_path, on_text))
    on_other = load_run_settings(local(tmp_path, on_text + 'gtfs_menu_noise_words = ["only"]\n'))
    assert on.run_hash({}) != on_other.run_hash({})


def test_the_lexicons_of_the_sure_kinds_of_the_gtfs_menu_are_word_lists_in_lower_case(tmp_path: Path) -> None:
    settings = load_answering_settings(None)
    assert "walk" in settings.gtfs_path_words and "distance" in settings.gtfs_distance_words
    assert "transfer" in settings.gtfs_transfer_words and "duration" in settings.gtfs_duration_words
    assert "compared to" in settings.gtfs_compare_words
    changed = load_answering_settings(local(tmp_path, '[answering]\ngtfs_path_words = ["Only", "only"]\n'))
    assert changed.gtfs_path_words == ("only",)
    with pytest.raises(ConfigError):
        load_answering_settings(local(tmp_path, '[answering]\ngtfs_compare_words = [""]\n'))


def test_the_word_lists_of_round_four_of_the_gtfs_menu_are_in_the_settings(tmp_path: Path) -> None:
    settings = load_answering_settings(None)
    assert "platform" in settings.gtfs_role_words and "bicycles" in settings.gtfs_bike_words
    assert "wheelchair" in settings.gtfs_wheelchair_words and "level" in settings.gtfs_flag_words
    assert "utc" in settings.gtfs_clock_words
    changed = load_answering_settings(local(tmp_path, '[answering]\ngtfs_role_words = ["Only", "only"]\n'))
    assert changed.gtfs_role_words == ("only",)
    with pytest.raises(ConfigError):
        load_answering_settings(local(tmp_path, '[answering]\ngtfs_clock_words = [""]\n'))


def test_the_settings_of_a_provider_that_is_off_are_not_in_the_run_hash_even_when_another_family_is_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An invented family X: its flag is family_think, its settings start with choose_links_.
    from genai_skopje.answering import config
    monkeypatch.setitem(config.PROVIDER_PREFIXES, "family_think", "choose_links_")

    def hash_of(text: str) -> str:
        return load_run_settings(local(tmp_path, f"[answering]\n{text}")).run_hash({})

    # X on, GTFS off: a gtfs_ setting is not in the hash, an X setting is.
    assert hash_of("family_think = true\n") == hash_of("family_think = true\ngtfs_pick = false\n")
    assert hash_of("family_think = true\n") != hash_of("family_think = true\nchoose_links_attempts = 1\n")
    # GTFS on, X off: an X setting is not in the hash, a gtfs_ one is.
    assert hash_of("family_gtfs = true\n") == hash_of("family_gtfs = true\nchoose_links_attempts = 1\n")
    assert hash_of("family_gtfs = true\n") != hash_of("family_gtfs = true\ngtfs_pick = false\n")
    # Every family off: none of them, as before.
    assert hash_of("") == hash_of("choose_links_attempts = 1\ngtfs_pick = false\n")


def test_the_audit_notes_settings_and_the_run_hash(tmp_path: Path) -> None:
    base = load_run_settings(None)
    audit = base.answering
    assert (audit.sql_audit_notes, audit.sql_audit_notes_max_chars, audit.sql_audit_notes_max_rows,
            audit.sql_audit_notes_max_seconds) == (False, 600, 30000, 3.0)
    # Off, the settings are not in the hash: it is the hash over the answering settings without them.
    prompts = {"a": "b"}
    # (with every family off the settings of the families are not in it either, as before the audit notes)
    without = {name: value for name, value in asdict(audit).items()
               if not name.startswith(("sql_audit_notes", "family_", *PROVIDER_PREFIXES.values()))}
    expected = settings_hash({"model": base.model, "answering": without, "packing": base.packing,
                              "retrieval": base.retrieval, "readers": base.readers, "tools": base.tools,
                              "prompts": base.prompt_hashes(prompts), "vision": base.vision})
    assert base.run_hash(prompts) == expected
    other = replace(base, answering=replace(audit, sql_audit_notes_max_chars=5, sql_audit_notes_max_rows=7,
                                            sql_audit_notes_max_seconds=1.5))
    assert other.run_hash(prompts) == base.run_hash(prompts)
    # On, they are: the flag and each of the two limits change the hash.
    on = replace(base, answering=replace(audit, sql_audit_notes=True))
    assert on.run_hash(prompts) != base.run_hash(prompts)
    for change in ({"sql_audit_notes_max_chars": 5}, {"sql_audit_notes_max_rows": 7},
                   {"sql_audit_notes_max_seconds": 1.5}):
        assert replace(on, answering=replace(on.answering, **change)).run_hash(prompts) != on.run_hash(prompts)
    # A local file may turn it on, and a limit of 0 rows or a flag that is no boolean is refused.
    loaded = load_answering_settings(local(tmp_path, "[answering]\nsql_audit_notes = true\n"))
    assert loaded.sql_audit_notes is True
    assert load_answering_settings(local(tmp_path, "[answering]\nsql_audit_notes_max_seconds = 0.5\n")
                                   ).sql_audit_notes_max_seconds == 0.5
    for bad in ("sql_audit_notes = 1", "sql_audit_notes_max_rows = 0", "sql_audit_notes_max_seconds = -1.0"):
        with pytest.raises(ConfigError):
            load_answering_settings(local(tmp_path, f"[answering]\n{bad}\n"))


def test_the_short_sentences_of_the_linked_family_are_off_by_default_and_checked(tmp_path: Path) -> None:
    # A guard test for the defaults and the checks: they hold since the settings were added.
    defaults = load_answering_settings()
    assert (defaults.linked_short_sentences, defaults.linked_sentence_max_chars) == (False, 220)
    with pytest.raises(ConfigError, match=r"linked_short_sentences must be true or false"):
        load_answering_settings(local(tmp_path, '[answering]\nlinked_short_sentences = "yes"\n'))
    with pytest.raises(ConfigError, match=r"linked_sentence_max_chars must be above 0"):
        load_answering_settings(local(tmp_path, "[answering]\nlinked_sentence_max_chars = 0\n"))


def test_the_short_sentences_are_in_the_hash_only_when_on_and_only_with_the_linked_family() -> None:
    from genai_skopje.answering.prompts import load_prompts

    settings, prompts = load_run_settings(), load_prompts()

    def hashed(**values: object) -> str:
        return replace(settings, answering=replace(settings.answering, **values)).run_hash(prompts.hashes)

    linked = hashed(family_linked=True)
    # Off, neither setting is part of the hash: a linked run keeps the hash it had before them.
    assert hashed(family_linked=True, linked_sentence_max_chars=100) == linked
    # On, they are, and each change of one changes the hash.
    on = hashed(family_linked=True, linked_short_sentences=True)
    assert on != linked
    assert hashed(family_linked=True, linked_short_sentences=True, linked_sentence_max_chars=100) != on
    # With the family off, they are never part of it.
    base = hashed()
    assert hashed(linked_short_sentences=True, linked_sentence_max_chars=100) == base
