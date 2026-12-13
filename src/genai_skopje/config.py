"""Where the challenge data lives and the readers' limits. Never hard-coded: an environment variable, else a local
TOML file; the reader limits default to settings.toml in this package."""

import codecs
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

ENV_VAR = "GENAI_SKOPJE_DATA_DIR"
CACHE_ENV_VAR = "GENAI_SKOPJE_CACHE_DIR"
OCR_ENV_VAR = "GENAI_SKOPJE_OCR_DIR"
DEFAULT_CONFIG_FILE = Path("config.local.toml")
SETTINGS_FILE = "settings.toml"
_READERS = "readers"
_SQLITE_INT32_MAX = 2_147_483_647
_LIMIT_MAXIMA = {
    "max_zip_depth": 32,
    "max_sqlite_value_bytes": _SQLITE_INT32_MAX,
    "max_sqlite_sql_bytes": _SQLITE_INT32_MAX,
    "max_sqlite_columns": 2000,
    "max_sqlite_expr_depth": 1000,
    "ocr_dpi": 600,
    "ocr_max_side": 16384,
    "ocr_rec_max_width": 8192,
}
# The smallest page side the detector works on, and the narrowest recognizer input (review 1, P2-1, 23.11.2026).
_LIMIT_MINIMA = {"ocr_max_side": 32, "ocr_rec_max_width": 320,
                 # A PDF table has at least two rows and two columns (round 019b, 25.11.2026).
                 "pdf_table_min_rows": 2, "pdf_table_max_columns": 2}
_PIN = re.compile(r"[0-9a-f]{64}")


class ConfigError(Exception):
    """The data folder is not configured, or the configured path or a setting is unusable."""


@dataclass(frozen=True)
class ReaderSettings:
    """The limits of the source readers (package B1a, 15.11.2026); see settings.toml for each one."""
    hash_block_bytes: int
    sniff_bytes: int
    max_chunk_chars: int
    text_encodings: tuple[str, ...]
    csv_delimiters: tuple[str, ...]
    csv_min_columns: int
    csv_consistent_share: float
    max_csv_field_chars: int
    max_json_bytes: int
    max_json_depth: int
    json_stream_buffer_bytes: int
    # The workbook readers (package B1b, 15.11.2026).
    max_markup_depth: int
    max_zip_members: int
    max_zip_member_bytes: int
    max_zip_total_bytes: int
    max_zip_ratio: int
    zip_ratio_min_bytes: int
    max_zip_memory_bytes: int
    max_zip_depth: int
    max_repeated_rows: int
    max_repeated_columns: int
    max_sheet_cells: int
    # Standard library readers (#653, 18.11.2026).
    max_xml_bytes: int
    max_xml_elements: int
    max_html_bytes: int
    max_docx_paragraphs: int
    max_sqlite_bytes: int
    max_sqlite_tables: int
    max_sqlite_rows: int
    max_ifc_bytes: int
    max_ifc_entities: int
    max_sqlite_value_bytes: int
    max_sqlite_sql_bytes: int
    max_sqlite_columns: int
    max_sqlite_expr_depth: int
    max_ifc_token_chars: int
    max_ifc_followed_entities: int
    # The PDF reader (#670, 19.11.2026).
    max_pdf_bytes: int
    max_pdf_pages: int
    max_pdf_text_chars: int
    # Tables found in the layout text of a PDF (round 019b, 25.11.2026).
    pdf_table_min_rows: int
    pdf_table_max_columns: int
    pdf_table_max_cell_chars: int
    pdf_table_min_filled_share: float
    pdf_table_min_full_rows_share: float
    pdf_table_max_value_words: int
    pdf_table_max_title_chars: int
    pdf_table_bullets: tuple[str, ...]
    # Raster, point cloud, GML and image readers (round 012, 23.11.2026).
    max_tiff_ifd_entries: int
    max_tiff_tag_bytes: int
    max_raster_bytes: int
    max_raster_memory_bytes: int
    max_raster_pixels: int
    max_raster_chunk_bytes: int
    max_raster_pixel_rows: int
    raster_block_pixels: int
    max_raster_block_rows: int
    max_las_bytes: int
    max_las_points: int
    max_las_point_rows: int
    las_batch_points: int
    las_grid_cells: int
    max_las_vlrs: int
    max_gml_coordinates: int
    max_image_header_bytes: int
    max_tiff_ifds: int
    # Deterministic OCR of images and scanned PDF pages (round 013, 23.11.2026); off while ocr_models_dir is empty.
    ocr_models_dir: str
    ocr_models_sha256: str
    ocr_dpi: int
    ocr_long_side: int
    ocr_max_boxes: int
    ocr_threads: int
    ocr_max_pages: int
    ocr_max_image_bytes: int
    ocr_max_image_pixels: int
    ocr_timeout_seconds: int
    ocr_min_page_text_chars: int
    # One bound on the OCR engine's arrays (review 1, P2-1, 23.11.2026).
    ocr_max_side: int
    ocr_rec_max_width: int


def resolve_data_dir(environ: Mapping[str, str], config_file: Path) -> Path:
    """Return the data folder from `ENV_VAR`, else from `[paths] data_dir` in `config_file`."""
    raw = environ.get(ENV_VAR, "").strip() or _from_config_file(config_file)
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"The data folder {path} does not exist.")
    if not path.is_dir():
        raise ConfigError(f"The data folder {path} is not a folder.")
    return path


def resolve_cache_dir(environ: Mapping[str, str], config_file: Path, data_dir: Path) -> Path | None:
    """The cache folder from `CACHE_ENV_VAR`, else `[paths] cache_dir`, else None (no cache)."""
    raw = environ.get(CACHE_ENV_VAR, "").strip()
    if not raw and config_file.is_file():
        value = _table(_read_config(config_file), "paths", config_file).get("cache_dir", "")
        raw = value.strip() if isinstance(value, str) else ""
    if not raw:
        return None
    path = Path(raw).expanduser().resolve()
    # The data folder is read only (CLAUDE.md, 15.11.2026).
    if path.is_relative_to(data_dir.resolve()):
        raise ConfigError(f"The cache folder {path} is inside the data folder {data_dir}; put it elsewhere.")
    return path


def load_reader_settings(config_file: Path | None = None) -> ReaderSettings:
    """The defaults of settings.toml, with `[readers]` of `config_file` over them when that file exists. The OCR
    models folder may also come from `[paths] ocr_models_dir`, and `OCR_ENV_VAR` wins over both."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _READERS, Path(SETTINGS_FILE))
    parsed = _read_config(config_file) if config_file is not None and config_file.is_file() else {}
    overrides = _table(parsed, _READERS, config_file)
    unknown = sorted(set(overrides) - {item.name for item in fields(ReaderSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown reader setting(s) {', '.join(unknown)} in [{_READERS}].")
    values = defaults | overrides
    paths = _table(parsed, "paths", config_file)
    if values["ocr_models_dir"] == "" and "ocr_models_dir" in paths:
        values["ocr_models_dir"] = paths["ocr_models_dir"]
    if from_env := os.environ.get(OCR_ENV_VAR, "").strip():
        values["ocr_models_dir"] = from_env
    return ReaderSettings(**{item.name: _checked(item.name, item.type, values[item.name])
                             for item in fields(ReaderSettings)})


def _checked(name: str, kind: object, value: object) -> object:
    if kind is str:
        if not isinstance(value, str):
            raise ConfigError(f"[{_READERS}] {name} must be text, not {value!r}.")
        if name == "ocr_models_sha256" and value.strip() and not _PIN.fullmatch(value.strip()):
            raise ConfigError(f"[{_READERS}] {name} must be empty or 64 lowercase hexadecimal digits.")
        return value.strip()
    # bool is an int in Python; "true" is never a limit (15.11.2026).
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"[{_READERS}] {name} must be a whole number, not {value!r}.")
        if value <= 0:
            raise ConfigError(f"[{_READERS}] {name} must be above 0, not {value}.")
        if (lower := _LIMIT_MINIMA.get(name)) is not None and value < lower:
            raise ConfigError(f"[{_READERS}] {name} must be at least {lower}, not {value}.")
        if (upper := _LIMIT_MAXIMA.get(name)) is not None and value > upper:
            raise ConfigError(f"[{_READERS}] {name} must be at most {upper}, not {value}.")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"[{_READERS}] {name} must be a number, not {value!r}.")
        if not 0 < value <= 1:
            raise ConfigError(f"[{_READERS}] {name} must be above 0 and at most 1, not {value}.")
        return float(value)
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise ConfigError(f"[{_READERS}] {name} must be a non-empty list of names, not {value!r}.")
    if name == "csv_delimiters" and any(len(v) != 1 for v in value):
        raise ConfigError(f"[{_READERS}] {name} must be single characters, not {value!r}.")
    if name == "text_encodings":
        from genai_skopje.readers.encoding import valid_text_codec

        resolved: list[str] = []
        for encoding in value:
            codec = valid_text_codec(encoding)
            if codec is None:
                try:
                    codecs.lookup(encoding)
                except LookupError:
                    raise ConfigError(f"[{_READERS}] {name}: unknown encoding {encoding}.") from None
                raise ConfigError(f"[{_READERS}] {name}: {encoding} is not an allowed encoding.")
            resolved.append(codec)
        return tuple(resolved)
    return tuple(value)


def _from_config_file(config_file: Path) -> str:
    if not config_file.is_file():
        raise ConfigError(
            f"Set the data folder: the environment variable {ENV_VAR}, or [paths] data_dir in {config_file}."
        )
    value = _table(_read_config(config_file), "paths", config_file).get("data_dir", "")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{config_file} has no [paths] data_dir.")
    return value.strip()


def _read_config(config_file: Path) -> dict:
    try:
        # utf-8-sig: Windows PowerShell 5.1 saves UTF-8 with a BOM (review, 15.11.2026).
        return tomllib.loads(config_file.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as error:
        raise ConfigError(f"{config_file} is not UTF-8 text ({error.reason}).") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{config_file} is not valid TOML: {error}") from error


def _table(settings: dict, name: str, config_file: Path) -> dict:
    table = settings.get(name, {})
    if not isinstance(table, dict):
        raise ConfigError(f"{config_file}: [{name}] must be a table.")
    return table
