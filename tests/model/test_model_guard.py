"""The model guard: before a run, the server and the model must be exactly the pinned ones and within the
challenge's rules (package D1 plan, 16.11.2026)."""

import pytest

from fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture
from genai_skopje.model.config import load_model_settings
from genai_skopje.model.guard import ModelIdentity, ModelRefused, check_loaded, check_model
from genai_skopje.model.server import ModelServer

PINS = {"name": "m:3b", "digest": "d" * 64, "runtime_version": "0.9.1"}


def show_body(parameters: object = 3_000_000_000, quantization: str = "F16",
              licence: object = "\n  Model licence v2\nSecond line.\n") -> dict:
    info = {} if parameters is None else {"general.parameter_count": parameters}
    return {"model_info": info, "details": {"quantization_level": quantization}, "license": licence}


def server_with(fake: FakeServer, *, version: str = "0.9.1", tags: list | None = None, show: dict | None = None,
                **overrides: object) -> ModelServer:
    fake.on("/api/version", Reply({"version": version}))
    fake.on("/api/tags", Reply({"models": [{"name": "m:3b", "digest": "d" * 64}] if tags is None else tags}))
    fake.on("/api/show", Reply(show_body() if show is None else show))
    return ModelServer(load_model_settings(None, {"endpoint": fake.url} | PINS | overrides))


def test_the_pinned_model_within_the_rules_passes_with_its_identity(fake: FakeServer) -> None:
    identity = check_model(server_with(fake))

    assert identity == ModelIdentity("d" * 64, 3_000_000_000, "F16", "0.9.1", "Model licence v2")


def test_one_parameter_over_three_billion_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="3000000001 parameters, over 3000000000"):
        check_model(server_with(fake, show=show_body(3_000_000_001)))


@pytest.mark.parametrize("parameters", [None, "3B", True])
def test_a_model_without_a_parameter_count_is_refused(fake: FakeServer, parameters: object) -> None:
    with pytest.raises(ModelRefused, match="no parameter count"):
        check_model(server_with(fake, show=show_body(parameters)))


def test_model_info_that_is_not_a_table_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="no parameter count"):
        check_model(server_with(fake, show={"model_info": [], "details": {"quantization_level": "F16"}}))


@pytest.mark.parametrize("quantization", ["Q4_K_M", "f16", ""])
def test_a_quantization_outside_the_allowed_ones_is_refused(fake: FakeServer, quantization: str) -> None:
    with pytest.raises(ModelRefused, match="quantization"):
        check_model(server_with(fake, show=show_body(quantization=quantization)))


def test_q8_0_is_allowed(fake: FakeServer) -> None:
    assert check_model(server_with(fake, show=show_body(quantization="Q8_0"))).quantization == "Q8_0"


def test_details_that_are_not_a_table_are_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="quantization"):
        check_model(server_with(fake, show={"model_info": {"general.parameter_count": 1}, "details": "x"}))


def test_another_digest_than_the_pinned_one_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="digest"):
        check_model(server_with(fake, tags=[{"name": "m:3b", "digest": "e" * 64}]))


def test_a_model_the_server_does_not_list_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="m:3b is not on the server"):
        check_model(server_with(fake, tags=[{"name": "other:1b", "digest": "d" * 64}]))


def test_the_model_is_also_found_by_its_model_field(fake: FakeServer) -> None:
    assert check_model(server_with(fake, tags=[{"model": "m:3b", "digest": "D" * 64}])).digest == "d" * 64


def test_another_runtime_version_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="server version 0.9.2, not the pinned 0.9.1"):
        check_model(server_with(fake, version="0.9.2"))


@pytest.mark.parametrize("empty", ["name", "digest", "runtime_version"])
def test_an_empty_pin_is_refused_before_asking_the_server(fake: FakeServer, empty: str) -> None:
    server = server_with(fake, **{empty: ""})

    with pytest.raises(ModelRefused, match=f"{empty} is not pinned"):
        check_model(server)
    assert fake.requests == []


@pytest.mark.parametrize("licence, head", [(None, ""), ("", ""), (3, ""), ("x" * 300, "x" * 200)])
def test_the_licence_head_is_its_first_line_cut_to_200_characters(fake: FakeServer, licence: object,
                                                                  head: str) -> None:
    assert check_model(server_with(fake, show=show_body(licence=licence))).licence_head == head


def loaded(fake: FakeServer, models: list[dict], **overrides: object) -> ModelServer:
    fake.on("/api/ps", Reply({"models": models}))
    return ModelServer(load_model_settings(None, {"endpoint": fake.url} | PINS | overrides))


def test_a_model_fully_on_the_gpu_passes(fake: FakeServer) -> None:
    check_loaded(loaded(fake, [{"name": "m:3b", "size": 100, "size_vram": 100}]))


def test_a_model_partly_on_the_cpu_is_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="99 of 100 bytes on the GPU"):
        check_loaded(loaded(fake, [{"name": "m:3b", "size": 100, "size_vram": 99}]))


def test_a_model_partly_on_the_cpu_passes_when_the_gpu_is_not_required(fake: FakeServer) -> None:
    check_loaded(loaded(fake, [{"name": "m:3b", "size": 100, "size_vram": 0}], require_full_gpu=False))


@pytest.mark.parametrize("models", [[], [{"name": "other", "size": 1, "size_vram": 1}]])
def test_a_model_that_is_not_loaded_is_refused(fake: FakeServer, models: list[dict]) -> None:
    with pytest.raises(ModelRefused, match="m:3b is not loaded"):
        check_loaded(loaded(fake, models))


def test_sizes_that_are_not_counts_are_refused(fake: FakeServer) -> None:
    with pytest.raises(ModelRefused, match="sizes"):
        check_loaded(loaded(fake, [{"name": "m:3b", "size": "100", "size_vram": 100}]))
