"""The client of the local model server: urllib only, one JSON request per call, every failure sorted into a
transient, a fatal or a protocol error (package D1 plan, 16.11.2026)."""

import socket
import urllib.error

import pytest

from fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from genai_skopje.model.config import load_model_settings
from genai_skopje.model.server import (ChatReply, ModelServer, ServerProtocolError, ServerRequestError,
                                       ServerUnavailable, image_message)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
MESSAGES = [{"role": "user", "content": "Q?"}]


def client(url: str, **overrides: object) -> ModelServer:
    return ModelServer(load_model_settings(None, {"endpoint": url, "name": "m:1b"} | overrides))


def test_chat_sends_the_pinned_options_and_reads_the_reply(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body('{"answer": "2.5"}', eval_count=7, prompt_eval_count=321)))

    reply = client(fake.url, seed=9).chat(MESSAGES, SCHEMA, 333)

    assert reply == ChatReply('{"answer": "2.5"}', 7, 321, "stop", reply.seconds)
    assert reply.seconds >= 0
    assert fake.bodies("/api/chat") == [{
        "model": "m:1b", "messages": MESSAGES, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "6h",
        "options": {"temperature": 0.0, "seed": 9, "num_ctx": 16384, "num_predict": 333}}]


def test_chat_without_a_schema_sends_no_format(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body()))

    client(fake.url).chat(MESSAGES, None, 10)

    assert "format" not in fake.bodies("/api/chat")[0]


def test_a_missing_eval_count_is_none(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=None, prompt_eval_count=None)))

    reply = client(fake.url).chat(MESSAGES, SCHEMA, 10)

    assert (reply.eval_count, reply.prompt_eval_count) == (None, None)


@pytest.mark.parametrize("reply, message", [
    (Reply({"error": "busy"}, 500), r"500 \(busy\)"),
    (Reply(raw=b"<html>", status=503), r"503\.$"),
    (Reply([1], status=502), r"502\.$"),
])
def test_a_server_error_is_transient(fake: FakeServer, reply: Reply, message: str) -> None:
    fake.on("/api/chat", reply)

    with pytest.raises(ServerUnavailable, match=message):
        client(fake.url).chat(MESSAGES, SCHEMA, 10)


@pytest.mark.parametrize("error", [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("connect"))])
def test_a_timeout_while_connecting_or_reading_is_transient(fake: FakeServer, error: Exception) -> None:
    server = client(fake.url)

    def late(request: object, timeout: float) -> None:
        raise error

    server._opener.open = late  # type: ignore[method-assign]

    with pytest.raises(ServerUnavailable, match="no answer within 300.0 s"):
        server.version()


def test_a_refused_connection_is_transient() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # Nothing listens on the port now.
    with pytest.raises(ServerUnavailable):
        client(f"http://127.0.0.1:{port}").version()


def test_a_timeout_is_transient(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(), delay=1.5))

    with pytest.raises(ServerUnavailable, match="no answer"):
        client(fake.url, request_timeout_seconds=0.2).chat(MESSAGES, SCHEMA, 10)


def test_a_dropped_connection_is_transient(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(drop=True))

    with pytest.raises(ServerUnavailable):
        client(fake.url).chat(MESSAGES, SCHEMA, 10)


def test_a_body_cut_short_is_transient(fake: FakeServer) -> None:
    class Short:
        def read(self) -> bytes:
            import http.client
            raise http.client.IncompleteRead(b"{")

        def __enter__(self) -> "Short":
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    server = client(fake.url)
    server._opener.open = lambda request, timeout: Short()  # type: ignore[method-assign]

    with pytest.raises(ServerUnavailable):
        server.version()


@pytest.mark.parametrize("status", [400, 404])
def test_a_client_error_is_fatal(fake: FakeServer, status: int) -> None:
    fake.on("/api/chat", Reply({"error": "model not found"}, status))

    with pytest.raises(ServerRequestError, match=f"{status}.*model not found"):
        client(fake.url).chat(MESSAGES, SCHEMA, 10)


@pytest.mark.parametrize("reply, message", [
    (Reply(raw=b"<html>"), "not JSON"),
    (Reply([1, 2]), "not a JSON object"),
    (Reply(chat_body(done=False)), "not done"),
    (Reply({"done": True, "message": {"role": "assistant"}}), "no message"),
    (Reply({"done": True}), "no message"),
    (Reply(chat_body() | {"eval_count": "7"}), "eval_count"),
    (Reply(chat_body() | {"prompt_eval_count": -1}), "prompt_eval_count"),
    (Reply(chat_body() | {"eval_count": True}), "eval_count"),
])
def test_a_reply_of_the_wrong_shape_is_a_protocol_error(fake: FakeServer, reply: Reply, message: str) -> None:
    fake.on("/api/chat", reply)

    with pytest.raises(ServerProtocolError, match=message):
        client(fake.url).chat(MESSAGES, SCHEMA, 10)


def test_version_tags_show_and_ps_return_the_server_data(fake: FakeServer) -> None:
    fake.on("/api/version", Reply({"version": "0.1.2"}))
    fake.on("/api/tags", Reply({"models": [{"name": "m:1b", "digest": "d1"}]}))
    fake.on("/api/show", Reply({"details": {"quantization_level": "F16"}}))
    fake.on("/api/ps", Reply({"models": [{"name": "m:1b", "size": 5, "size_vram": 5}]}))
    server = client(fake.url)

    assert server.version() == "0.1.2"
    assert server.tags() == [{"name": "m:1b", "digest": "d1"}]
    assert server.show() == {"details": {"quantization_level": "F16"}}
    assert server.ps() == [{"name": "m:1b", "size": 5, "size_vram": 5}]
    assert fake.bodies("/api/show") == [{"model": "m:1b"}]
    assert [method for method, _, _ in fake.requests] == ["GET", "GET", "POST", "GET"]


@pytest.mark.parametrize("path, body, call", [
    ("/api/version", {"v": 1}, "version"),
    ("/api/version", {"version": 3}, "version"),
    ("/api/tags", {"models": "x"}, "tags"),
    ("/api/ps", {}, "ps"),
    ("/api/ps", {"models": [1]}, "ps"),
])
def test_server_data_of_the_wrong_shape_is_a_protocol_error(fake: FakeServer, path: str, body: object,
                                                            call: str) -> None:
    fake.on(path, Reply(body))

    with pytest.raises(ServerProtocolError):
        getattr(client(fake.url), call)()


def test_load_asks_for_the_model_with_an_empty_prompt_and_the_run_context(fake: FakeServer) -> None:
    fake.on("/api/generate", Reply({"model": "m:1b", "response": "", "done": True, "done_reason": "load"}))

    client(fake.url).load()

    assert fake.bodies("/api/generate") == [{"model": "m:1b", "prompt": "", "stream": False, "keep_alive": "6h",
                                             "options": {"num_ctx": 16384}}]


def test_load_that_generated_something_is_a_protocol_error(fake: FakeServer) -> None:
    fake.on("/api/generate", Reply({"response": "Hello", "done": True}))

    with pytest.raises(ServerProtocolError, match="generated"):
        client(fake.url).load()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308, 300])
def test_a_redirect_is_refused_and_never_followed(fake: FakeServer, status: int) -> None:
    # Loopback only: a redirect could send the prompt to another host (review, 16.11.2026). The other host is a
    # second loopback server here: no network in the tests.
    elsewhere = FakeServer().on("/api/version", Reply({"version": "elsewhere"}))
    try:
        fake.on("/api/version", Reply({}, status, headers={"Location": f"{elsewhere.url}/api/version"}))

        with pytest.raises(ServerRequestError, match=f"{status}"):
            client(fake.url).version()

        assert elsewhere.requests == []
    finally:
        elsewhere.close()


def test_no_proxy_is_used_even_when_one_is_configured(fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    # Loopback only: an environment proxy must never see a prompt (decision of 16.11.2026).
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://10.255.255.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    fake.on("/api/version", Reply({"version": "1"}))

    assert client(fake.url, request_timeout_seconds=2).version() == "1"


@pytest.mark.parametrize("think, sent", [(None, False), (True, True), (False, False)])
def test_a_call_may_think_or_not_whatever_the_setting(fake: FakeServer, think: bool | None, sent: bool) -> None:
    # The agent's plan call (#680, 20.11.2026): thinking per call, the setting when the call names none.
    fake.on("/api/chat", Reply(chat_body()))

    client(fake.url).chat(MESSAGES, SCHEMA, 10, think=think)

    assert fake.bodies("/api/chat")[0]["think"] is sent


def test_chat_reads_thinking_and_generate_raw_sends_raw_format_and_stop(fake: FakeServer) -> None:
    body = chat_body("", eval_count=80, prompt_eval_count=40, done_reason="length")
    body["message"]["thinking"] = "Step 1: check column"
    fake.on("/api/chat", Reply(body))
    fake.on("/api/generate", Reply({
        "model": "m:1b", "response": '{"answer": "ok"}', "done": True, "done_reason": "stop",
        "eval_count": 12, "prompt_eval_count": 125,
    }))

    srv = client(fake.url)
    r1 = srv.chat(MESSAGES, SCHEMA, 80, think=True)
    assert r1.thinking == "Step 1: check column" and r1.done_reason == "length" and r1.content == ""

    r2 = srv.generate_raw("RAW_PROMPT", SCHEMA, 256, stop=("<|im_end|>",))
    assert (r2.content, r2.eval_count, r2.prompt_eval_count, r2.done_reason) == ('{"answer": "ok"}', 12, 125, "stop")
    assert fake.bodies("/api/generate") == [{
        "model": "m:1b", "prompt": "RAW_PROMPT", "raw": True, "stream": False, "keep_alive": "6h",
        "format": SCHEMA,
        "options": {"temperature": 0.0, "seed": 42, "num_ctx": 16384, "num_predict": 256, "stop": ["<|im_end|>"]},
    }]


def test_chat_template_reads_go_template_from_show_and_falls_back_on_renderer(fake: FakeServer) -> None:
    # 1. Model with a Go chat template in /api/show
    fake.on("/api/show", Reply({
        "template": (
            '{{- range .Messages }}<|start|>{{ .Role }}<|sep|>'
            '{{- if eq .Role "assistant" }}<reasoning>\n{{ .Thinking }}\n</reasoning>\n{{- end }}'
            '{{ .Content }}<|end|>\n{{- end }}<|start|>assistant<|sep|>'
        ),
        "parameters": 'stop "<|end|>"\ntemperature 0.5\n',
    }))
    tpl = client(fake.url).chat_template()
    rendered = tpl.render_closed_thinking(
        [{"role": "system", "content": "Sys {content}"}, {"role": "user", "content": "Ask {json}"}],
        "partial plan",
    )
    assert rendered == (
        "<|start|>system<|sep|>Sys {content}<|end|>\n"
        "<|start|>user<|sep|>Ask {json}<|end|>\n"
        "<|start|>assistant<|sep|><reasoning>\npartial plan\n</reasoning>\n"
    )
    assert tpl.stop_tokens == ("<|end|>",)

    # 2. Model using renderer_parser (template == "{{ .Prompt }}") falls back cleanly to [model] settings
    fake.on("/api/show", Reply({"template": "{{ .Prompt }}", "parameters": "temperature 1\n"}))
    tpl2 = client(fake.url).chat_template()
    rendered2 = tpl2.render_closed_thinking([{"role": "user", "content": "Hi"}], "thought")
    assert rendered2.endswith("<think>\nthought\n</think>\n") and tpl2.stop_tokens == ("<|im_end|>",)


def test_chat_optional_sampling_overrides_keep_seed_fixed_and_omit_unset(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body('{"answer": "a"}')), Reply(chat_body('{"answer": "b"}')))
    srv = client(fake.url)
    srv.chat(MESSAGES, SCHEMA, 128, think=True)
    srv.chat(MESSAGES, SCHEMA, 128, think=True, temperature=0.6, top_p=0.95, top_k=20)
    b0, b1 = fake.bodies("/api/chat")
    assert b0["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 16384, "num_predict": 128}
    assert "top_p" not in b0["options"] and "top_k" not in b0["options"]
    assert b1["options"] == {
        "temperature": 0.6, "seed": 42, "num_ctx": 16384, "num_predict": 128, "top_p": 0.95, "top_k": 20,
    }


# Images for the model's descriptions (round 013, 23.11.2026): the same chat call, its message with the images.
def test_an_image_message_carries_the_images_as_base64_text() -> None:
    message = image_message("Describe it.", [b"\x89PNG\r\n", b"\xff\xd8\xff"])

    assert message == {"role": "user", "content": "Describe it.", "images": ["iVBORw0K", "/9j/"]}
    assert all(isinstance(image, str) for image in message["images"])


def test_an_image_message_without_images_has_an_empty_list() -> None:
    assert image_message("Describe it.", []) == {"role": "user", "content": "Describe it.", "images": []}


def test_chat_sends_an_image_message_unchanged(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body("A map.")))
    message = image_message("Describe it.", [b"\x89PNG\r\n"])

    client(fake.url).chat([message], None, 64, think=False)

    body = fake.bodies("/api/chat")[0]
    assert body["messages"] == [{"role": "user", "content": "Describe it.", "images": ["iVBORw0K"]}]
    assert body["think"] is False and body["options"]["num_predict"] == 64


@pytest.mark.parametrize("show, expected", [
    ({"capabilities": ["completion", "vision"]}, ("completion", "vision")),
    ({"capabilities": ["completion"]}, ("completion",)),
    ({"capabilities": []}, ()),
    ({"details": {"quantization_level": "F16"}}, ()),
    ({"capabilities": None}, ()),
], ids=["with-vision", "without-vision", "empty", "missing", "null"])
def test_capabilities_are_those_the_server_shows_for_the_model(fake: FakeServer, show: dict,
                                                               expected: tuple) -> None:
    fake.on("/api/show", Reply(show))

    assert client(fake.url).capabilities() == expected
    assert fake.bodies("/api/show") == [{"model": "m:1b"}]


@pytest.mark.parametrize("capabilities", ["vision", [1], ["vision", None], {"vision": True}],
                         ids=["text", "number", "none-item", "object"])
def test_capabilities_of_the_wrong_shape_are_a_protocol_error(fake: FakeServer, capabilities: object) -> None:
    fake.on("/api/show", Reply({"capabilities": capabilities}))

    with pytest.raises(ServerProtocolError, match="capabilities"):
        client(fake.url).capabilities()
