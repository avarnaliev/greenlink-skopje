"""A client of the local model server (package D1, 16.11.2026): urllib only, one JSON request per call, never
through a proxy. Every failure is one of three kinds: transient (no answer, a 5xx, a timeout, a dropped connection),
fatal (a 4xx: the request itself is wrong) or a protocol error (an answer of the wrong shape)."""

import base64
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from genai_skopje.model.config import ModelSettings

_STOP_LINE = re.compile(r"^\s*stop\s+(.+?)\s*$", re.MULTILINE)
_THINK_TEMPLATE = re.compile(
    r"(<[^<>\n{}]+>[ \t]*\n?)\{\{-?\s*\.Thinking\s*-?\}\}(\n?</[^<>\n{}]+>[ \t]*\n?)"
)
_ROLE_OPEN = re.compile(r"([^\n{}]+)\{\{-?\s*\.Role\s*-?\}\}([^\n{}]*\n?)")
_CONTENT_CLOSE = re.compile(r"\{\{-?\s*\.Content\s*-?\}\}([^\n{}]+\n?)")


class ServerError(Exception):
    """The model server did not give a usable answer."""


class ServerUnavailable(ServerError):
    """No answer, a server error or a timeout: the same request may work again."""


class ServerRequestError(ServerError):
    """The server refused the request (4xx): sending it again does not help."""


class ServerProtocolError(ServerError):
    """The server answered, but not in the expected shape."""


@dataclass(frozen=True)
class ChatReply:
    content: str
    # Generated and prompt tokens as the server counted them; None when it did not say.
    eval_count: int | None
    prompt_eval_count: int | None
    done_reason: str
    seconds: float
    thinking: str = ""


@dataclass(frozen=True)
class ChatTemplate:
    """Chat and thinking delimiters resolved from /api/show or [model] settings (never hardcoded in code)."""
    role_template: str
    assistant_prefix: str
    think_start: str
    think_end: str
    stop_tokens: tuple[str, ...]

    def render_closed_thinking(self, messages: list[dict], thinking: str) -> str:
        """Render the original chat messages plus an assistant turn whose thinking is closed."""
        rendered = "".join(
            _render_role(self.role_template, str(msg["role"]), str(msg["content"]))
            for msg in messages
        )
        return rendered + self.assistant_prefix + self.think_start + thinking + self.think_end


def _render_role(template: str, role: str, content: str) -> str:
    """Substitute {role} and {content} once without re-scanning inserted text."""
    role_i = template.index("{role}")
    content_i = template.index("{content}")
    if role_i < content_i:
        return (template[:role_i] + role + template[role_i + len("{role}"):content_i]
                + content + template[content_i + len("{content}"):])
    return (template[:content_i] + content + template[content_i + len("{content}"):role_i]
            + role + template[role_i + len("{role}"):])


def _parse_stop_value(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            parsed = json.loads(text)
            if isinstance(parsed, str):
                return parsed
        except ValueError:
            pass
    return text


def template_from_show(show: Mapping[str, object], fallback: ChatTemplate) -> ChatTemplate:
    """Derive chat/thinking delimiters from an Ollama /api/show response, falling back field-by-field to settings."""
    stops = fallback.stop_tokens
    params = show.get("parameters")
    if isinstance(params, str):
        found_stops = [_parse_stop_value(m.group(1)) for m in _STOP_LINE.finditer(params)]
        found_stops = [s for s in found_stops if s]
        if found_stops:
            stops = tuple(dict.fromkeys(found_stops))
    tpl = show.get("template")
    if not isinstance(tpl, str) or tpl.strip() in ("", "{{ .Prompt }}", "{{.Prompt}}"):
        return replace(fallback, stop_tokens=stops)
    role_template = fallback.role_template
    assistant_prefix = fallback.assistant_prefix
    think_start = fallback.think_start
    think_end = fallback.think_end
    role_m = _ROLE_OPEN.search(tpl)
    close_m = _CONTENT_CLOSE.search(tpl)
    if role_m and close_m:
        role_open, role_sep = role_m.group(1), role_m.group(2)
        role_close = close_m.group(1)
        role_template = f"{role_open}{{role}}{role_sep}{{content}}{role_close}"
        assistant_prefix = f"{role_open}assistant{role_sep}"
    think_m = _THINK_TEMPLATE.search(tpl)
    if think_m:
        think_start, think_end = think_m.group(1), think_m.group(2)
    return ChatTemplate(role_template, assistant_prefix, think_start, think_end, stops)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Every redirect is a refused request; any other 3xx already is (urllib's default error handler)."""

    def redirect_request(self, req: urllib.request.Request, fp: http.client.HTTPResponse, code: int, msg: str,
                         headers: object, newurl: str) -> None:
        fp.close()
        raise ServerRequestError(f"{urllib.parse.urlsplit(req.full_url).path}: redirect {code} refused; the model "
                                 f"server must answer itself.")


class ModelServer:
    def __init__(self, settings: ModelSettings, clock: Callable[[], float] = time.monotonic) -> None:
        self.settings = settings
        self._clock = clock
        self._chat_template: ChatTemplate | None = None
        # An empty ProxyHandler: the environment's proxy is never used for the loopback server (16.11.2026); and no
        # redirect is followed: it could lead off this machine (review, 16.11.2026).
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def version(self) -> str:
        version = self._request("GET", "/api/version").get("version")
        if not isinstance(version, str):
            raise ServerProtocolError(f"/api/version: no version, but {version!r}.")
        return version

    def tags(self) -> list[dict]:
        return self._models(self._request("GET", "/api/tags"), "/api/tags")

    def show(self) -> dict:
        return self._request("POST", "/api/show", {"model": self.settings.name})

    def capabilities(self) -> tuple[str, ...]:
        """What the model can do, as /api/show lists it, e.g. "vision"; none when the server does not say."""
        capabilities = self.show().get("capabilities")
        if capabilities is None:
            return ()
        if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
            raise ServerProtocolError("/api/show: the capabilities are not a list of names.")
        return tuple(capabilities)

    def ps(self) -> list[dict]:
        return self._models(self._request("GET", "/api/ps"), "/api/ps")

    def load(self) -> None:
        """Load the model with the run's context and keep it loaded: an empty prompt generates nothing."""
        body = self._request("POST", "/api/generate", {
            "model": self.settings.name, "prompt": "", "stream": False, "keep_alive": self.settings.keep_alive,
            "options": {"num_ctx": self.settings.num_ctx}})
        if body.get("response"):
            raise ServerProtocolError("/api/generate: loading the model generated text.")

    def chat(self, messages: list[dict], schema: dict | None, num_predict: int,
             think: bool | None = None, *, temperature: float | None = None,
             top_p: float | None = None, top_k: int | None = None) -> ChatReply:
        """One chat call, not streamed, with the pinned options and at most num_predict tokens; with thinking when
        `think` says so, else as the setting says (no thinking by default). The agent's plan call names its own
        (#680, 20.11.2026). Optional temperature/top_p/top_k override only the thinking call (017-c); seed stays fixed."""
        request = {"model": self.settings.name, "messages": messages, "stream": False,
                   "think": self.settings.think if think is None else think}
        if schema is not None:
            request["format"] = schema
        options: dict[str, object] = {
            "temperature": self.settings.temperature if temperature is None else temperature,
            "seed": self.settings.seed,
            "num_ctx": self.settings.num_ctx,
            "num_predict": num_predict,
        }
        if top_p is not None:
            options["top_p"] = top_p
        if top_k is not None:
            options["top_k"] = top_k
        request |= {"keep_alive": self.settings.keep_alive, "options": options}
        start = self._clock()
        body = self._request("POST", "/api/chat", request)
        seconds = self._clock() - start
        if body.get("done") is not True:
            raise ServerProtocolError("/api/chat: the reply is not done.")
        message = body.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ServerProtocolError("/api/chat: the reply has no message content.")
        thinking = message.get("thinking")
        if thinking is not None and not isinstance(thinking, str):
            raise ServerProtocolError("/api/chat: the reply message thinking is not text.")
        return ChatReply(message["content"], _count(body, "eval_count"), _count(body, "prompt_eval_count"),
                         str(body.get("done_reason", "")), seconds, thinking or "")

    def chat_template(self) -> ChatTemplate:
        """Resolved chat/thinking template from /api/show with [model] settings fallback (cached per server)."""
        if self._chat_template is None:
            s = self.settings
            fallback = ChatTemplate(s.chat_role_template, s.chat_assistant_prefix, s.think_start_tag,
                                    s.think_end_tag, s.chat_stop_tokens)
            try:
                shown = self.show()
            except ServerError:
                shown = {}
            self._chat_template = template_from_show(shown, fallback)
        return self._chat_template

    def generate_raw(self, prompt: str, schema: dict | None, num_predict: int, *,
                     stop: tuple[str, ...] = ()) -> ChatReply:
        """One raw generation call (/api/generate with raw=True) for force-closing truncated thinking."""
        options: dict[str, object] = {"temperature": self.settings.temperature, "seed": self.settings.seed,
                                      "num_ctx": self.settings.num_ctx, "num_predict": num_predict}
        if stop:
            options["stop"] = list(stop)
        request: dict[str, object] = {"model": self.settings.name, "prompt": prompt, "raw": True, "stream": False,
                                      "keep_alive": self.settings.keep_alive, "options": options}
        if schema is not None:
            request["format"] = schema
        start = self._clock()
        body = self._request("POST", "/api/generate", request)
        seconds = self._clock() - start
        if body.get("done") is not True:
            raise ServerProtocolError("/api/generate: the reply is not done.")
        response = body.get("response")
        if not isinstance(response, str):
            raise ServerProtocolError("/api/generate: the reply has no response text.")
        return ChatReply(response, _count(body, "eval_count", "/api/generate"),
                         _count(body, "prompt_eval_count", "/api/generate"),
                         str(body.get("done_reason", "")), seconds)

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.settings.endpoint + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=self.settings.request_timeout_seconds) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = _detail(error)
            if error.code >= 500:
                raise ServerUnavailable(f"{path}: server error {error.code}{detail}.") from error
            raise ServerRequestError(f"{path}: request refused with {error.code}{detail}.") from error
        except TimeoutError as error:
            raise ServerUnavailable(f"{path}: no answer within {self.settings.request_timeout_seconds} s.") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise ServerUnavailable(
                    f"{path}: no answer within {self.settings.request_timeout_seconds} s.") from error
            raise ServerUnavailable(f"{path}: the server cannot be reached ({error.reason}).") from error
        except (OSError, http.client.HTTPException) as error:
            raise ServerUnavailable(f"{path}: the connection broke ({type(error).__name__}).") from error
        try:
            parsed = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ServerProtocolError(f"{path}: the reply is not JSON.") from error
        if not isinstance(parsed, dict):
            raise ServerProtocolError(f"{path}: the reply is not a JSON object.")
        return parsed

    @staticmethod
    def _models(body: dict, path: str) -> list[dict]:
        models = body.get("models")
        if not isinstance(models, list) or not all(isinstance(item, dict) for item in models):
            raise ServerProtocolError(f"{path}: no list of models.")
        return models


def _count(body: dict, key: str, path: str = "/api/chat") -> int | None:
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ServerProtocolError(f"{path}: {key} is {value!r}, not a count.")
    return value


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        message = json.loads(error.read()).get("error")
    except (OSError, ValueError, AttributeError):
        message = None
    finally:
        error.close()
    return f" ({message})" if isinstance(message, str) and message else ""


def image_message(text: str, images: Sequence[bytes]) -> dict:
    """A user message with images, as the server's chat takes them: base64 text (round 013, 23.11.2026)."""
    return {"role": "user", "content": text, "images": [base64.b64encode(image).decode("ascii") for image in images]}
