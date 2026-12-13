from pathlib import Path

import pytest

from genai_skopje.config import CACHE_ENV_VAR, ConfigError, load_reader_settings, resolve_cache_dir


def config(tmp_path: Path, text: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding=encoding)
    return path


def test_the_defaults_come_from_the_settings_file_in_the_package(tmp_path: Path) -> None:
    settings = load_reader_settings(tmp_path / "absent.toml")

    assert settings.max_json_bytes == 20 * 1024 * 1024
    assert settings.max_xml_bytes == 64 * 1024 * 1024
    assert settings.max_xml_elements == 5_000_000
    assert settings.max_html_bytes == 20 * 1024 * 1024
    assert settings.max_docx_paragraphs == 100_000
    assert settings.max_sqlite_bytes == 512 * 1024 * 1024
    assert settings.max_sqlite_tables == 200
    assert settings.max_sqlite_rows == 2_000_000
    assert settings.max_ifc_bytes == 64 * 1024 * 1024
    assert settings.max_ifc_entities == 500_000
    assert settings.max_zip_depth == 1
    assert settings.text_encodings == ("utf-8", "cp1252")
    assert settings.csv_delimiters == (",", ";", "\t", "|")
    assert settings.max_chunk_chars > 0 and settings.sniff_bytes > 0
    assert load_reader_settings() == settings


def test_one_key_in_the_local_config_overrides_its_default(tmp_path: Path) -> None:
    settings = load_reader_settings(config(tmp_path, "[readers]\nmax_chunk_chars = 500\n"))

    assert settings.max_chunk_chars == 500
    assert settings.max_json_bytes == load_reader_settings().max_json_bytes


def test_a_local_config_with_a_bom_is_read(tmp_path: Path) -> None:
    # Some editors and shells save UTF-8 with a BOM (review, 15.11.2026).
    settings = load_reader_settings(config(tmp_path, "[readers]\nsniff_bytes = 1024\n", "utf-8-sig"))

    assert settings.sniff_bytes == 1024


@pytest.mark.parametrize("line, message", [
    ("max_chunk_charz = 5", "unknown reader setting.*max_chunk_charz"),
    ('max_chunk_chars = "500"', "max_chunk_chars must be a whole number"),
    ("max_chunk_chars = true", "max_chunk_chars must be a whole number"),
    ("max_chunk_chars = 1.5", "max_chunk_chars must be a whole number"),
    ("max_chunk_chars = 0", "max_chunk_chars must be above 0"),
    ("max_chunk_chars = -1", "max_chunk_chars must be above 0"),
    ("csv_consistent_share = 0", "csv_consistent_share must be above 0 and at most 1"),
    ("csv_consistent_share = 1.01", "csv_consistent_share must be above 0 and at most 1"),
    ('csv_consistent_share = "0.9"', "csv_consistent_share must be a number"),
    ('text_encodings = "utf-8"', "text_encodings must be a non-empty list of names"),
    ("text_encodings = []", "text_encodings must be a non-empty list of names"),
    ('text_encodings = ["no-such-codec"]', "text_encodings: unknown encoding no-such-codec"),
    ('text_encodings = ["utf-8-sig"]', "text_encodings: utf-8-sig is not an allowed encoding"),
    ('text_encodings = ["undefined"]', "text_encodings: undefined is not an allowed encoding"),
    ('text_encodings = ["unicode_escape"]', "text_encodings: unicode_escape is not an allowed encoding"),
    ('text_encodings = ["raw_unicode_escape"]', "text_encodings: raw_unicode_escape is not an allowed encoding"),
    ('text_encodings = ["utf-16"]', "text_encodings: utf-16 is not an allowed encoding"),
    ('text_encodings = ["utf-32"]', "text_encodings: utf-32 is not an allowed encoding"),
    ('text_encodings = ["iso-2022-jp"]', "text_encodings: iso-2022-jp is not an allowed encoding"),
    ('text_encodings = ["charmap"]', "text_encodings: charmap is not an allowed encoding"),
    ('text_encodings = ["base64"]', "text_encodings: base64 is not an allowed encoding"),
    ('text_encodings = ["windows 1251"]', "text_encodings: windows 1251 is not an allowed encoding"),
    ('csv_delimiters = [",;"]', "csv_delimiters must be single characters"),
], ids=["unknown-key", "text", "bool", "float", "zero", "negative", "share-zero", "share-above-one", "share-text",
        "encodings-text", "encodings-empty", "encodings-unknown", "encodings-utf8-sig", "encodings-undefined",
        "encodings-escape", "encodings-raw-escape", "encodings-utf16", "encodings-utf32", "encodings-iso2022jp",
        "encodings-charmap", "encodings-base64", "encodings-space", "delimiter-two-chars"])
def test_a_bad_reader_setting_is_a_config_error(tmp_path: Path, line: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_reader_settings(config(tmp_path, f"[readers]\n{line}\n"))


def test_allowed_whatwg_text_encodings_are_canonicalized(tmp_path: Path) -> None:
    loaded = load_reader_settings(
        config(tmp_path, '[readers]\ntext_encodings = ["utf-8", "windows-1251", "x-mac-cyrillic"]\n')
    )
    assert loaded.text_encodings == ("utf-8", "cp1251", "mac-cyrillic")


def test_the_share_may_be_exactly_one(tmp_path: Path) -> None:
    assert load_reader_settings(config(tmp_path, "[readers]\ncsv_consistent_share = 1\n")).csv_consistent_share == 1


def test_readers_must_be_a_table(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"\[readers\] must be a table"):
        load_reader_settings(config(tmp_path, 'readers = "fast"\n'))


def test_no_cache_folder_is_none(tmp_path: Path) -> None:
    data = tmp_path / "data"

    assert resolve_cache_dir({}, tmp_path / "absent.toml", data) is None
    assert resolve_cache_dir({}, config(tmp_path, "[paths]\n"), data) is None


def test_the_cache_folder_comes_from_the_environment_before_the_config_file(tmp_path: Path) -> None:
    file = config(tmp_path, f'[paths]\ncache_dir = "{(tmp_path / "file").as_posix()}"\n')
    data = tmp_path / "data"

    assert resolve_cache_dir({CACHE_ENV_VAR: str(tmp_path / "env")}, file, data) == (tmp_path / "env").resolve()
    assert resolve_cache_dir({CACHE_ENV_VAR: "  "}, file, data) == (tmp_path / "file").resolve()


@pytest.mark.parametrize("inside", ["", "cache"], ids=["the-data-folder", "a-subfolder"])
def test_a_cache_folder_inside_the_data_folder_is_refused(tmp_path: Path, inside: str) -> None:
    # The data folder is read only (CLAUDE.md, 15.11.2026).
    data = tmp_path / "data"

    with pytest.raises(ConfigError, match="cache folder .* is inside the data folder"):
        resolve_cache_dir({CACHE_ENV_VAR: str(data / inside)}, tmp_path / "absent.toml", data)


# The limits of the PDF reader (#670, 19.11.2026).
PDF_SETTINGS = ("max_pdf_bytes", "max_pdf_pages", "max_pdf_text_chars")


def test_the_pdf_limits_have_defaults(tmp_path: Path) -> None:
    settings = load_reader_settings(tmp_path / "absent.toml")

    assert settings.max_pdf_bytes == 64 * 1024 * 1024
    assert settings.max_pdf_pages == 2000
    assert settings.max_pdf_text_chars == 5_000_000


def test_the_pdf_limits_are_overridden_in_the_local_config(tmp_path: Path) -> None:
    settings = load_reader_settings(config(tmp_path, "[readers]\nmax_pdf_bytes = 1\nmax_pdf_pages = 2\n"
                                                     "max_pdf_text_chars = 3\n"))

    assert (settings.max_pdf_bytes, settings.max_pdf_pages, settings.max_pdf_text_chars) == (1, 2, 3)
    assert settings.max_ifc_entities == load_reader_settings().max_ifc_entities


@pytest.mark.parametrize("name", PDF_SETTINGS)
@pytest.mark.parametrize("value, message", [("0", "must be above 0"), ("-1", "must be above 0"),
                                            ("true", "must be a whole number"), ('"100"', "must be a whole number"),
                                            ("1.5", "must be a whole number")],
                         ids=["zero", "negative", "bool", "text", "float"])
def test_a_bad_pdf_limit_is_a_config_error(tmp_path: Path, name: str, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=f"{name} {message}"):
        load_reader_settings(config(tmp_path, f"[readers]\n{name} = {value}\n"))


def test_the_zip_depth_limit_is_overridden_in_the_local_config(tmp_path: Path) -> None:
    settings = load_reader_settings(config(tmp_path, "[readers]\nmax_zip_depth = 3\n"))

    assert settings.max_zip_depth == 3
    assert settings.max_zip_members == load_reader_settings().max_zip_members


@pytest.mark.parametrize("value, message", [
    ("0", "must be above 0"), ("-1", "must be above 0"), ("true", "must be a whole number"),
    ('"1"', "must be a whole number"), ("1.5", "must be a whole number"),
], ids=["zero", "negative", "bool", "text", "float"])
def test_a_bad_zip_depth_limit_is_a_config_error(tmp_path: Path, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=f"max_zip_depth {message}"):
        load_reader_settings(config(tmp_path, f"[readers]\nmax_zip_depth = {value}\n"))


def test_the_zip_depth_limit_enforces_upper_bound(tmp_path: Path) -> None:
    assert load_reader_settings(config(tmp_path, "[readers]\nmax_zip_depth = 32\n")).max_zip_depth == 32
    for bad in (33, 10000):
        with pytest.raises(ConfigError, match="max_zip_depth must be at most 32"):
            load_reader_settings(config(tmp_path, f"[readers]\nmax_zip_depth = {bad}\n"))


# Deterministic OCR of images and scanned PDF pages (round 013, 23.11.2026).
OCR_LIMITS = ("ocr_dpi", "ocr_long_side", "ocr_max_boxes", "ocr_threads", "ocr_max_pages", "ocr_max_image_bytes",
              "ocr_max_image_pixels", "ocr_timeout_seconds", "ocr_min_page_text_chars")
PIN = "0123456789abcdef" * 4
OCR_ENV_VAR = "GENAI_SKOPJE_OCR_DIR"


@pytest.fixture
def no_ocr_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv(OCR_ENV_VAR, raising=False)
    return monkeypatch


def test_the_ocr_settings_have_defaults_and_ocr_is_off(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch) -> None:
    settings = load_reader_settings(tmp_path / "absent.toml")

    assert (settings.ocr_models_dir, settings.ocr_models_sha256) == ("", "")
    assert (settings.ocr_dpi, settings.ocr_long_side, settings.ocr_max_boxes, settings.ocr_threads) == (200, 1920,
                                                                                                         1000, 4)
    assert (settings.ocr_max_pages, settings.ocr_max_image_bytes, settings.ocr_max_image_pixels) == (
        50, 32 * 1024 * 1024, 40_000_000)
    assert (settings.ocr_timeout_seconds, settings.ocr_min_page_text_chars) == (300, 16)


def test_the_ocr_settings_are_overridden_in_the_local_config(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch) -> None:
    text = "".join(f"{name} = {index + 2}\n" for index, name in enumerate(OCR_LIMITS))
    settings = load_reader_settings(config(tmp_path, f'[readers]\nocr_models_dir = " models "\n'
                                                     f'ocr_models_sha256 = "{PIN}"\n{text}'))

    assert (settings.ocr_models_dir, settings.ocr_models_sha256) == ("models", PIN)
    assert [getattr(settings, name) for name in OCR_LIMITS] == list(range(2, 2 + len(OCR_LIMITS)))


@pytest.mark.parametrize("name", OCR_LIMITS)
@pytest.mark.parametrize("value, message", [("0", "must be above 0"), ("-1", "must be above 0"),
                                            ("true", "must be a whole number"), ('"100"', "must be a whole number"),
                                            ("1.5", "must be a whole number")],
                         ids=["zero", "negative", "bool", "text", "float"])
def test_a_bad_ocr_limit_is_a_config_error(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch, name: str, value: str,
                                           message: str) -> None:
    with pytest.raises(ConfigError, match=f"{name} {message}"):
        load_reader_settings(config(tmp_path, f"[readers]\n{name} = {value}\n"))


def test_the_ocr_dpi_is_at_most_600(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch) -> None:
    assert load_reader_settings(config(tmp_path, "[readers]\nocr_dpi = 600\n")).ocr_dpi == 600
    with pytest.raises(ConfigError, match="ocr_dpi must be at most 600, not 601"):
        load_reader_settings(config(tmp_path, "[readers]\nocr_dpi = 601\n"))


@pytest.mark.parametrize("line, message", [
    ("ocr_models_dir = 123", "ocr_models_dir must be text"),
    ("ocr_models_dir = []", "ocr_models_dir must be text"),
    ("ocr_models_sha256 = 1", "ocr_models_sha256 must be text"),
    (f'ocr_models_sha256 = "{PIN.upper()}"', "ocr_models_sha256 must be empty or 64 lowercase hexadecimal"),
    (f'ocr_models_sha256 = "{PIN[:63]}"', "ocr_models_sha256 must be empty or 64 lowercase hexadecimal"),
    (f'ocr_models_sha256 = "{PIN}0"', "ocr_models_sha256 must be empty or 64 lowercase hexadecimal"),
    (f'ocr_models_sha256 = "{PIN[:63]}g"', "ocr_models_sha256 must be empty or 64 lowercase hexadecimal"),
], ids=["dir-number", "dir-list", "pin-number", "pin-upper", "pin-63", "pin-65", "pin-not-hex"])
def test_a_bad_ocr_text_setting_is_a_config_error(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch, line: str,
                                                  message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_reader_settings(config(tmp_path, f"[readers]\n{line}\n"))


def test_the_ocr_pin_may_be_empty_or_exactly_64_lowercase_hex(tmp_path: Path,
                                                              no_ocr_env: pytest.MonkeyPatch) -> None:
    padded = config(tmp_path, f'[readers]\nocr_models_sha256 = " {PIN} "\n')
    assert load_reader_settings(padded).ocr_models_sha256 == PIN
    assert load_reader_settings(config(tmp_path, '[readers]\nocr_models_sha256 = ""\n')).ocr_models_sha256 == ""


def test_the_ocr_models_dir_comes_from_paths_when_readers_leaves_it_empty(tmp_path: Path,
                                                                          no_ocr_env: pytest.MonkeyPatch) -> None:
    assert load_reader_settings(config(tmp_path, '[paths]\nocr_models_dir = " models/ocr "\n')).ocr_models_dir == (
        "models/ocr")
    both = config(tmp_path, '[paths]\nocr_models_dir = "paths"\n[readers]\nocr_models_dir = "readers"\n')
    assert load_reader_settings(both).ocr_models_dir == "readers"
    with pytest.raises(ConfigError, match="ocr_models_dir must be text"):
        load_reader_settings(config(tmp_path, "[paths]\nocr_models_dir = 7\n"))


def test_the_environment_wins_for_the_ocr_models_dir(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch) -> None:
    file = config(tmp_path, '[paths]\nocr_models_dir = "paths"\n[readers]\nocr_models_dir = "readers"\n')

    no_ocr_env.setenv(OCR_ENV_VAR, " env/ocr ")
    assert load_reader_settings(file).ocr_models_dir == "env/ocr"
    assert load_reader_settings(tmp_path / "absent.toml").ocr_models_dir == "env/ocr"
    no_ocr_env.setenv(OCR_ENV_VAR, "  ")
    assert load_reader_settings(file).ocr_models_dir == "readers"


# One bound on the OCR engine's arrays (review 1, P2-1, 23.11.2026): the longest side of a page and the widest
# recognizer input.
def test_the_ocr_size_bounds_have_defaults(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch) -> None:
    settings = load_reader_settings(tmp_path / "absent.toml")

    assert (settings.ocr_max_side, settings.ocr_rec_max_width) == (4096, 2048)


@pytest.mark.parametrize("name, low, high", [("ocr_max_side", 32, 16384), ("ocr_rec_max_width", 320, 8192)])
def test_the_ocr_size_bounds_are_checked_on_both_ends(tmp_path: Path, no_ocr_env: pytest.MonkeyPatch, name: str,
                                                      low: int, high: int) -> None:
    for value in (low, high):
        assert getattr(load_reader_settings(config(tmp_path, f"[readers]\n{name} = {value}\n")), name) == value
    with pytest.raises(ConfigError, match=f"{name} must be at least {low}, not {low - 1}"):
        load_reader_settings(config(tmp_path, f"[readers]\n{name} = {low - 1}\n"))
    with pytest.raises(ConfigError, match=f"{name} must be at most {high}, not {high + 1}"):
        load_reader_settings(config(tmp_path, f"[readers]\n{name} = {high + 1}\n"))
    for value, message in (("0", "must be above 0"), ("true", "must be a whole number"),
                           ('"64"', "must be a whole number")):
        with pytest.raises(ConfigError, match=f"{name} {message}"):
            load_reader_settings(config(tmp_path, f"[readers]\n{name} = {value}\n"))
