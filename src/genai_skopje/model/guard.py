"""The model guard (package D1, 16.11.2026): before a run, the server and the model must be exactly the pinned ones
(name, digest, server version) and within the challenge's rules (at most 3 billion parameters) and ours (full or
8-bit weights, fully on the GPU). Anything else is refused before the first question."""

from dataclasses import dataclass

from genai_skopje.model.server import ModelServer

# The licence goes into the run log by its first line only.
LICENCE_HEAD_CHARS = 200
_PINS = ("name", "digest", "runtime_version")


class ModelRefused(Exception):
    """The server or the model is not the pinned one, or breaks a rule."""


@dataclass(frozen=True)
class ModelIdentity:
    """What the run log records about the model."""
    digest: str
    parameters: int
    quantization: str
    runtime_version: str
    licence_head: str


def check_model(server: ModelServer) -> ModelIdentity:
    """The identity of the pinned model on the server, or ModelRefused."""
    settings = server.settings
    for pin in _PINS:
        if not getattr(settings, pin):
            raise ModelRefused(f"[model] {pin} is not pinned; set it in config.local.toml.")
    version = server.version()
    if version != settings.runtime_version:
        raise ModelRefused(f"The model server is server version {version}, not the pinned "
                           f"{settings.runtime_version}.")
    listed = [item for item in server.tags() if settings.name in (item.get("name"), item.get("model"))]
    if not listed:
        raise ModelRefused(f"The model {settings.name} is not on the server.")
    digest = str(listed[0].get("digest", "")).lower()
    if digest != settings.digest.lower():
        raise ModelRefused(f"The model {settings.name} has the digest {digest}, not the pinned {settings.digest}.")
    shown = server.show()
    info = shown.get("model_info")
    parameters = info.get("general.parameter_count") if isinstance(info, dict) else None
    if isinstance(parameters, bool) or not isinstance(parameters, int):
        raise ModelRefused(f"The model {settings.name} reports no parameter count.")
    if parameters > settings.max_parameters:
        raise ModelRefused(f"The model {settings.name} has {parameters} parameters, over {settings.max_parameters}.")
    details = shown.get("details")
    quantization = details.get("quantization_level") if isinstance(details, dict) else None
    if quantization not in settings.allowed_quantizations:
        raise ModelRefused(f"The model {settings.name} has the quantization {quantization!r}, not one of "
                           f"{', '.join(settings.allowed_quantizations)}.")
    return ModelIdentity(digest, parameters, quantization, version, _licence_head(shown.get("license")))


def check_loaded(server: ModelServer) -> None:
    """The pinned model is loaded, and fully on the GPU when require_full_gpu."""
    settings = server.settings
    loaded = [item for item in server.ps() if settings.name in (item.get("name"), item.get("model"))]
    if not loaded:
        raise ModelRefused(f"The model {settings.name} is not loaded.")
    size, on_gpu = loaded[0].get("size"), loaded[0].get("size_vram")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (size, on_gpu)):
        raise ModelRefused(f"The model {settings.name} reports no sizes ({size!r}, {on_gpu!r}).")
    if settings.require_full_gpu and on_gpu < size:
        raise ModelRefused(f"The model {settings.name} is partly on the CPU: {on_gpu} of {size} bytes on the GPU.")


def _licence_head(licence: object) -> str:
    if not isinstance(licence, str):
        return ""
    lines = [line.strip() for line in licence.splitlines() if line.strip()]
    return lines[0][:LICENCE_HEAD_CHARS] if lines else ""
