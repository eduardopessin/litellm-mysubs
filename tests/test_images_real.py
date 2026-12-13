"""`/v1/images/generations` and `/v1/images/edits` served from Codex, read by the OpenAI SDK.

Everything between the client and the upstream is real: the proxy app and its two Images
endpoints, a real `litellm.Router` with the Images route bound on it, and
`openai.AsyncOpenAI` as the client. Only the subscription's HTTP is faked.

The ChatGPT subscription has no Images endpoint; the picture is made by the hosted
``image_generation`` tool, called by the chat model the client names. What is pinned here:

- the request that goes upstream is omp's hosted one (``images/openai-hosted.ts``): the
  tool, the forced ``tool_choice``, omp's instruction, the prompt and the images to edit;
- the ``image_generation_call`` the backend answers with reaches the client as the Images
  API's ``data[0].b64_json`` — before this the turn ran and its result was dropped;
- what the route cannot do is refused with a 400 instead of answered with something else;
- a turn that ends without an image is a failure, not a 200 with an empty ``data``;
- the turn is logged and priced under the wire identity, like every other route.
"""

from __future__ import annotations

import base64
import io
from collections.abc import AsyncIterator, Iterable
from types import SimpleNamespace
from typing import Any

import httpx
import litellm
import litellm.proxy.proxy_server as proxy_server
import openai
import pytest
from litellm.integrations.custom_logger import CustomLogger

from litellm_mysubs import images as images_route
from litellm_mysubs import plugin
from litellm_mysubs.transport.client import UpstreamError
from litellm_mysubs.turns import _Turn
from litellm_mysubs.wire import images
from tests.test_plugin import FakeTransport, install_transport

CODEX = "mysubs/codex/gpt-5.5"
ANTIGRAVITY = "mysubs/antigravity/gemini-3-pro"
OPERATOR = "gpt-image-1"

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 56
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 48
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 60
PNG_B64 = base64.b64encode(PNG).decode()
WEBP_B64 = base64.b64encode(WEBP).decode()

USAGE = {
    "input_tokens": 120,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 45,
    "output_tokens_details": {"reasoning_tokens": 12},
    "total_tokens": 165,
}


def image_item(result: str | None = WEBP_B64, **fields: Any) -> dict[str, Any]:
    """The item the tool call ends as. ``status`` stays ``generating``: omp marks a call
    that carries a result completed itself (`handleOutputItemDone`), so the backend is
    taken not to."""
    return {
        "type": "image_generation_call",
        "id": "ig_up",
        "status": "generating",
        "result": result,
        **fields,
    }


def message_item(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_up",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def image_turn(*items: dict[str, Any], terminal: bool = True) -> list[dict[str, Any]]:
    """A Codex Responses stream for a carrier turn: the tool call's progress events, each
    finished item, and a terminal event that does not repeat ``output``."""
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"id": "resp_up", "status": "in_progress"}},
        {"type": "response.in_progress", "response": {"id": "resp_up", "status": "in_progress"}},
    ]
    for index, item in enumerate(items):
        opened = {key: value for key, value in item.items() if key != "result"}
        events.append({"type": "response.output_item.added", "output_index": index, "item": opened})
        if item["type"] == "image_generation_call":
            events += [
                {
                    "type": f"response.image_generation_call.{step}",
                    "output_index": index,
                    "item_id": item["id"],
                }
                for step in ("in_progress", "generating")
            ]
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    if terminal:
        events.append(
            {
                "type": "response.completed",
                "response": {"id": "resp_up", "status": "completed", "usage": USAGE},
            }
        )
    return events


@pytest.fixture(autouse=True)
def proxy(monkeypatch: pytest.MonkeyPatch) -> Iterable[litellm.Router]:
    """The proxy app answering with a real Router, the Images route bound on it."""
    plugin.uninstall()
    router = litellm.Router(
        model_list=[
            {
                "model_name": CODEX,
                "litellm_params": {"model": "openai/gpt-5.5"},
                "model_info": {"id": CODEX, "mysubs_provider": "openai-codex"},
            },
            {
                "model_name": ANTIGRAVITY,
                "litellm_params": {"model": "gemini/gemini-3-pro"},
                "model_info": {"id": ANTIGRAVITY, "mysubs_provider": "google-antigravity"},
            },
            {
                "model_name": OPERATOR,
                "litellm_params": {"model": "openai/gpt-image-1", "api_key": "sk-operator"},
            },
        ]
    )
    assert plugin.bind_images_route(router)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", None)
    yield router
    plugin.uninstall()


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy"
    ) as client:
        yield client


@pytest.fixture
async def client(http: httpx.AsyncClient) -> AsyncIterator[openai.AsyncOpenAI]:
    """The OpenAI SDK pointed at the proxy app."""
    sdk = openai.AsyncOpenAI(
        api_key="unused", base_url="http://proxy/v1", http_client=http, max_retries=0
    )
    yield sdk


def sent(transport: FakeTransport) -> dict[str, Any]:
    """The body of the one request that went upstream."""
    (spec,) = transport.specs
    return dict(spec.body)


class TestAnImagesClientGetsTheFile:
    async def test_the_tool_calls_result_is_the_image(self, client: openai.AsyncOpenAI) -> None:
        """The measured defect: the backend made the image and nothing delivered it."""
        install_transport(FakeTransport(image_turn(image_item(revised_prompt="A red fox."))))

        response = await client.images.generate(model=CODEX, prompt="a fox")

        assert response.data is not None
        (image,) = response.data
        assert image.b64_json == WEBP_B64
        assert image.revised_prompt == "A red fox."
        assert image.url is None
        assert response.created > 0

    async def test_the_request_upstream_is_omps_hosted_one(
        self, client: openai.AsyncOpenAI
    ) -> None:
        transport = install_transport(FakeTransport(image_turn(image_item())))

        await client.images.generate(model=CODEX, prompt="a fox")

        body = sent(transport)
        assert body["model"] == "gpt-5.5"
        assert body["tools"] == [
            {"type": "image_generation", "action": "generate", "output_format": "webp"}
        ]
        # Forced: left to choose, a chat model may answer in prose and bill the turn.
        assert body["tool_choice"] == {"type": "image_generation"}
        assert body["instructions"] == images.IMAGE_SYSTEM_INSTRUCTION
        assert body["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "a fox"}]}
        ]
        assert body["store"] is False
        assert body["stream"] is True

    async def test_it_goes_out_as_a_chat_turn_does(self, client: openai.AsyncOpenAI) -> None:
        """Same token, same headers, same endpoint: nothing about the credential or the
        identity is this route's own."""
        transport = install_transport(FakeTransport(image_turn(image_item())))

        await client.images.generate(model=CODEX, prompt="a fox")

        (spec,) = transport.specs
        assert spec.url == plugin.CODEX_URL
        assert spec.provider == "codex"
        assert spec.headers["Authorization"] == "Bearer tok-codex"

    async def test_what_the_client_asks_of_the_file_reaches_the_tool(
        self, client: openai.AsyncOpenAI
    ) -> None:
        transport = install_transport(FakeTransport(image_turn(image_item(PNG_B64))))

        await client.images.generate(
            model=CODEX,
            prompt="a fox",
            size="1536x1024",
            quality="high",
            background="transparent",
            output_format="png",
            n=1,
            response_format="b64_json",
        )

        assert sent(transport)["tools"] == [
            {
                "type": "image_generation",
                "action": "generate",
                "output_format": "png",
                "size": "1536x1024",
                "quality": "high",
                "background": "transparent",
            }
        ]

    async def test_the_response_describes_the_file_it_carries(
        self, client: openai.AsyncOpenAI
    ) -> None:
        """The format is read off the bytes, and the rest is what the upstream reported:
        the backend picks the image model and may not honour what was asked."""
        item = image_item(PNG_B64, size="1024x1536", quality="medium", background="opaque")
        install_transport(FakeTransport(image_turn(item)))

        response = await client.images.generate(model=CODEX, prompt="a fox", size="1024x1024")

        assert response.output_format == "png"
        assert response.size == "1024x1536"
        assert response.quality == "medium"
        assert response.background == "opaque"

    async def test_a_value_the_sdk_does_not_know_does_not_cost_the_image(
        self, client: openai.AsyncOpenAI
    ) -> None:
        item = image_item(size="2048x2048", quality="ultra")
        install_transport(FakeTransport(image_turn(item)))

        response = await client.images.generate(model=CODEX, prompt="a fox")

        assert response.data is not None and response.data[0].b64_json == WEBP_B64
        assert response.size is None
        assert response.quality is None

    async def test_the_usage_is_the_carriers(self, client: openai.AsyncOpenAI) -> None:
        install_transport(FakeTransport(image_turn(image_item())))

        response = await client.images.generate(model=CODEX, prompt="a fox")

        assert response.usage is not None
        assert response.usage.input_tokens == 120
        assert response.usage.output_tokens == 45
        assert response.usage.total_tokens == 165

    async def test_text_beside_the_image_does_not_hide_it(
        self, client: openai.AsyncOpenAI
    ) -> None:
        turn = image_turn(image_item(), message_item("Here is your fox."))
        install_transport(FakeTransport(turn))

        response = await client.images.generate(model=CODEX, prompt="a fox")

        assert response.data is not None and [i.b64_json for i in response.data] == [WEBP_B64]


class TestAnEditSendsTheImages:
    async def test_uploaded_files_become_the_turns_input_images(
        self, client: openai.AsyncOpenAI
    ) -> None:
        transport = install_transport(FakeTransport(image_turn(image_item())))

        response = await client.images.edit(
            model=CODEX,
            prompt="make it night",
            image=[("day.png", io.BytesIO(PNG), "image/png"), ("more.jpg", io.BytesIO(JPEG))],
        )

        assert response.data is not None and response.data[0].b64_json == WEBP_B64
        body = sent(transport)
        assert body["tools"][0]["action"] == "edit"
        (turn,) = body["input"]
        assert turn["content"] == [
            {"type": "input_text", "text": "make it night"},
            {
                "type": "input_image",
                "detail": "auto",
                "image_url": f"data:image/png;base64,{PNG_B64}",
            },
            {
                "type": "input_image",
                "detail": "auto",
                # The media type is read off the bytes: the proxy hands over the content
                # of an upload, not the type its part declared.
                "image_url": f"data:image/jpeg;base64,{base64.b64encode(JPEG).decode()}",
            },
        ]

    async def test_a_data_url_in_a_json_body_is_an_input_image_too(
        self, http: httpx.AsyncClient
    ) -> None:
        """omp's JSON form (``images-server.ts :: parseJson``): references by data URL."""
        transport = install_transport(FakeTransport(image_turn(image_item())))

        answer = await http.post(
            "/v1/images/generations",
            json={
                "model": CODEX,
                "prompt": "make it night",
                "images": [f"data:image/png;base64,{PNG_B64}"],
            },
        )

        assert answer.status_code == 200, answer.text
        body = sent(transport)
        assert body["tools"][0]["action"] == "edit"
        assert body["input"][0]["content"][1]["image_url"] == f"data:image/png;base64,{PNG_B64}"


class TestWhatTheRouteCannotDoIsRefused:
    @pytest.mark.parametrize(
        ("extra", "reason"),
        [
            pytest.param({"n": 2}, "n must be 1", id="more-than-one"),
            pytest.param({"n": 0}, "n must be a positive integer", id="zero"),
            pytest.param({"response_format": "url"}, "URL responses are not supported", id="url"),
            pytest.param({"stream": True}, "streaming image responses", id="stream"),
            pytest.param({"size": ""}, "size must be a non-empty string", id="empty-size"),
            pytest.param(
                {"image": "https://example.com/fox.png"},
                "input image URLs are not supported",
                id="image-url",
            ),
        ],
    )
    async def test_with_a_400_and_nothing_sent_upstream(
        self, http: httpx.AsyncClient, extra: dict[str, Any], reason: str
    ) -> None:
        transport = install_transport(FakeTransport(image_turn(image_item())))

        answer = await http.post(
            "/v1/images/generations", json={"model": CODEX, "prompt": "a fox", **extra}
        )

        assert answer.status_code == 400, answer.text
        assert reason in answer.json()["error"]["message"]
        assert transport.specs == []

    async def test_a_mask_is_refused_rather_than_ignored(self, client: openai.AsyncOpenAI) -> None:
        """Dropped, the edit would run over the whole image while the client believes it
        was confined to the mask."""
        transport = install_transport(FakeTransport(image_turn(image_item())))

        with pytest.raises(openai.BadRequestError, match="mask is not supported"):
            await client.images.edit(
                model=CODEX,
                prompt="make it night",
                image=("day.png", io.BytesIO(PNG), "image/png"),
                mask=("mask.png", io.BytesIO(PNG), "image/png"),
            )

        assert transport.specs == []

    async def test_another_subscriptions_model_is_refused(self, client: openai.AsyncOpenAI) -> None:
        """Handed to LiteLLM's native path it would answer 401: there is no credential
        for it outside the store."""
        transport = install_transport(FakeTransport(image_turn(image_item())))

        with pytest.raises(openai.BadRequestError, match="does not support image generation"):
            await client.images.generate(model=ANTIGRAVITY, prompt="a fox")

        assert transport.specs == []


class TestATurnWithoutAnImageFails:
    async def test_a_refusal_is_the_clients_to_change(self, client: openai.AsyncOpenAI) -> None:
        """The model answered, in words. Asking again would spend the subscription on the
        same answer, so it is not a status a client retries."""
        install_transport(FakeTransport(image_turn(message_item("I can't generate that."))))

        with pytest.raises(openai.BadRequestError, match=r"I can't generate that\."):
            await client.images.generate(model=CODEX, prompt="a fox")

    async def test_a_long_refusal_is_cut(self, client: openai.AsyncOpenAI) -> None:
        install_transport(FakeTransport(image_turn(message_item("no " * 400))))

        with pytest.raises(openai.BadRequestError) as raised:
            await client.images.generate(model=CODEX, prompt="a fox")

        assert "…" in str(raised.value)
        assert len(str(raised.value)) < 1000

    async def test_an_empty_turn_is_the_upstreams_failure(self, client: openai.AsyncOpenAI) -> None:
        install_transport(FakeTransport(image_turn(image_item(result=None))))

        with pytest.raises(openai.APIStatusError, match="carried no image") as raised:
            await client.images.generate(model=CODEX, prompt="a fox")

        assert raised.value.status_code == 502

    async def test_a_stream_cut_before_the_image_fails(self, client: openai.AsyncOpenAI) -> None:
        install_transport(FakeTransport(image_turn(terminal=False)))

        with pytest.raises(openai.APIStatusError, match="ended before terminal") as raised:
            await client.images.generate(model=CODEX, prompt="a fox")

        assert raised.value.status_code == 502

    async def test_a_stream_cut_after_the_image_still_delivers_it(
        self, client: openai.AsyncOpenAI
    ) -> None:
        """As omp's ``parseSse``: the file arrived whole, and failing the request would
        throw away an image the subscription already paid for."""
        install_transport(FakeTransport(image_turn(image_item(), terminal=False)))

        response = await client.images.generate(model=CODEX, prompt="a fox")

        assert response.data is not None and response.data[0].b64_json == WEBP_B64

    async def test_a_failed_response_says_why(self, client: openai.AsyncOpenAI) -> None:
        failed = {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"code": "server_error", "message": "image backend unavailable"},
            },
        }
        install_transport(FakeTransport([*image_turn(terminal=False), failed]))

        with pytest.raises(openai.APIStatusError, match="image backend unavailable") as raised:
            await client.images.generate(model=CODEX, prompt="a fox")

        assert raised.value.status_code == 502

    async def test_a_quota_refusal_stays_a_429(self, client: openai.AsyncOpenAI) -> None:
        install_transport(FakeTransport(error=UpstreamError(429, '{"error": "usage limit"}')))

        with pytest.raises(openai.RateLimitError):
            await client.images.generate(model=CODEX, prompt="a fox")


class SpendRows(CustomLogger):
    """The rows LiteLLM's success callbacks receive, as a spend logger reads them."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []

    async def async_log_success_event(
        self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        self.rows.append(kwargs.get("standard_logging_object") or {})


async def test_the_turn_is_logged_and_priced_under_the_wire_identity(
    client: openai.AsyncOpenAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route never reaches LiteLLM's `@client` wrapper, so without `_logged` there is
    no spend row at all — and an Images response is priced per image against an image
    model's rate, which a chat model does not have. The carrier's tokens are what the
    subscription spent."""
    spend = SpendRows()
    monkeypatch.setattr(litellm, "callbacks", [spend])
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/gpt-5.5",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 1e-05,
        },
    )
    install_transport(FakeTransport(image_turn(image_item())))

    await client.images.generate(model=CODEX, prompt="a fox")

    (row,) = spend.rows
    assert row["model"] == "openai/gpt-5.5"
    assert row["custom_llm_provider"] == "openai"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (120, 45)
    assert row["response_cost"] == pytest.approx(120 * 1e-06 + 45 * 1e-05)


class TestTheRouteIsBoundOnTheRouter:
    async def test_an_operators_image_model_is_left_alone(
        self, proxy: litellm.Router, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unmarked and carrying its own key: the call belongs to the operator, and the
        Codex subscription must not answer it."""
        transport = install_transport(FakeTransport(image_turn(image_item())))
        plugin.unbind_images_route()
        calls: list[dict[str, Any]] = []

        async def native(*args: Any, **kwargs: Any) -> str:
            calls.append({"args": args, **kwargs})
            return "native"

        monkeypatch.setattr(proxy, "aimage_generation", native, raising=False)
        assert plugin.bind_images_route(proxy)

        assert await proxy.aimage_generation("a fox", model=OPERATOR) == "native"

        assert calls == [{"args": (), "prompt": "a fox", "model": OPERATOR}]
        assert transport.specs == []

    async def test_the_positional_form_is_served_too(self, proxy: litellm.Router) -> None:
        """`Router.aimage_generation(prompt, model)` is how a library caller writes it."""
        transport = install_transport(FakeTransport(image_turn(image_item())))

        response = await proxy.aimage_generation("a fox", CODEX)

        assert response.data[0].b64_json == WEBP_B64
        assert sent(transport)["input"][0]["content"][0]["text"] == "a fox"

    async def test_edits_are_bound_with_generations(self, proxy: litellm.Router) -> None:
        transport = install_transport(FakeTransport(image_turn(image_item())))

        response = await proxy.aimage_edit(model=CODEX, prompt="night", image=io.BytesIO(PNG))

        assert response.data[0].b64_json == WEBP_B64
        assert sent(transport)["tools"][0]["action"] == "edit"

    def test_binding_twice_keeps_the_original(self, proxy: litellm.Router) -> None:
        """A second bind would save our own wrapper as the original, and unbinding would
        then restore the wrapper."""
        assert plugin.bind_images_route(proxy) is False
        assert plugin.bind_images_route(None) is False

    async def test_unbinding_restores_what_the_router_had(self) -> None:
        async def generation(**kwargs: Any) -> str:
            return "generation"

        async def edit(**kwargs: Any) -> str:
            return "edit"

        router = SimpleNamespace(model_list=[], aimage_generation=generation, aimage_edit=edit)
        assert plugin.bind_images_route(router)
        assert router.aimage_generation is not generation
        assert router.aimage_edit is not edit

        plugin.unbind_images_route()

        assert router.aimage_generation is generation
        assert router.aimage_edit is edit

    def test_a_router_without_the_calls_is_not_bound(self) -> None:
        assert plugin.bind_images_route(SimpleNamespace(model_list=[])) is False


class TestDispatchImages:
    async def test_a_name_that_is_not_ours_is_not_served(self) -> None:
        assert await plugin.dispatch_images("generations", model="dall-e-3", prompt="x") is None

    async def test_a_codex_name_is_served_without_a_router(self) -> None:
        """A direct library call has no deployment to read the provider from."""
        install_transport(FakeTransport(image_turn(image_item())))

        response = await plugin.dispatch_images("generations", model="gpt-5.5", prompt="a fox")

        assert response.data[0].b64_json == WEBP_B64

    async def test_an_edit_needs_an_image(self) -> None:
        install_transport(FakeTransport(image_turn(image_item())))

        with pytest.raises(litellm.exceptions.BadRequestError, match="at least one input image"):
            await plugin.dispatch_images("edits", model="gpt-5.5", prompt="night")


class TestTheReader:
    def test_a_terminal_response_that_repeats_its_output_wins(self) -> None:
        """omp's ``parseSse``: the terminal ``output`` when it has any, else the items
        each ``output_item.done`` delivered."""
        reader = images_route._HostedImageReader(_Turn())
        reader.feed({"type": "response.output_item.done", "item": image_item(PNG_B64)})
        reader.feed(
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": [image_item(WEBP_B64)]},
            }
        )

        assert reader.done
        assert [image.data for image in reader.result().images] == [WEBP_B64]

    def test_a_terminal_output_without_the_file_does_not_hide_it(self) -> None:
        reader = images_route._HostedImageReader(_Turn())
        reader.feed({"type": "response.output_item.done", "item": image_item(PNG_B64)})
        reader.feed({"type": "response.output_item.done", "item": "junk"})
        reader.feed(
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": [image_item(None)]},
            }
        )

        assert [image.data for image in reader.result().images] == [PNG_B64]

    def test_the_usage_lands_on_the_turn(self) -> None:
        turn = _Turn()
        reader = images_route._HostedImageReader(turn)

        for event in image_turn(image_item()):
            assert reader.feed(event) == []

        assert reader.close() == []
        assert turn.usage is not None
        assert (turn.usage.prompt_tokens, turn.usage.completion_tokens) == (120, 45)

    def test_an_error_event_raises(self) -> None:
        reader = images_route._HostedImageReader(_Turn())

        with pytest.raises(plugin.StreamError, match="Codex error event: boom"):
            reader.feed({"type": "error", "message": "boom"})


class TestParseRequest:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(PNG, ("image/png", PNG_B64), id="bytes"),
            pytest.param(io.BytesIO(PNG), ("image/png", PNG_B64), id="file"),
            pytest.param(("a.bin", PNG, "image/x-custom"), ("image/x-custom", PNG_B64), id="tuple"),
            pytest.param(("a.png", io.BytesIO(PNG)), ("image/png", PNG_B64), id="tuple-no-type"),
            pytest.param(f"data:image/webp;base64,{WEBP_B64}", ("image/webp", WEBP_B64), id="url"),
            pytest.param(PNG_B64, ("image/png", PNG_B64), id="base64"),
            pytest.param({"url": f"data:image/png;base64,{PNG_B64}"}, ("image/png", PNG_B64)),
            pytest.param(
                {"image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}, ("image/png", PNG_B64)
            ),
            pytest.param(b"not an image", ("image/png", "bm90IGFuIGltYWdl"), id="unknown-bytes"),
        ],
    )
    def test_an_input_image_in_every_shape_it_arrives_in(
        self, value: object, expected: tuple[str, str]
    ) -> None:
        request = images.parse_request({"prompt": "x", "image": value}, "edits")

        (image,) = request.input_images
        assert (image.mime_type, image.data) == expected

    @pytest.mark.parametrize("value", [42, {"url": 42}, {}, "", io.StringIO("text")])
    def test_an_input_image_that_is_none_of_them_is_refused(self, value: object) -> None:
        with pytest.raises(images.ImageRequestError):
            images.parse_request({"prompt": "x", "image": [value]}, "edits")

    @pytest.mark.parametrize("prompt", [None, "", 42])
    def test_the_prompt_is_required(self, prompt: object) -> None:
        with pytest.raises(images.ImageRequestError, match="prompt must be a non-empty string"):
            images.parse_request({"prompt": prompt}, "generations")

    def test_a_multipart_count_is_read_as_digits(self) -> None:
        assert images.parse_request({"prompt": "x", "n": "1"}, "generations").prompt == "x"
        with pytest.raises(images.ImageRequestError, match="n must be 1"):
            images.parse_request({"prompt": "x", "n": "3"}, "generations")
        with pytest.raises(images.ImageRequestError, match="positive integer"):
            images.parse_request({"prompt": "x", "n": "many"}, "generations")

    @pytest.mark.parametrize(
        ("payload", "size"),
        [
            ({"size": "1024x1024"}, "1024x1024"),
            ({"size": "auto"}, "auto"),
            ({"image_size": "1536x1024", "size": "1024x1024"}, "1536x1024"),
            ({"aspect_ratio": "1:1"}, "1024x1024"),
            ({"aspect_ratio": "9:16"}, "1024x1536"),
            ({"aspect_ratio": "3:4"}, "1024x1536"),
            ({"aspect_ratio": "16:9"}, "1536x1024"),
            ({"aspect_ratio": "4:3"}, "1536x1024"),
            ({"aspect_ratio": "21:9"}, None),
            ({"aspect_ratio": "1:1", "size": "1536x1024"}, "1536x1024"),
            ({}, None),
        ],
    )
    def test_the_size_is_omps(self, payload: dict[str, Any], size: str | None) -> None:
        """``resolveOpenAIImageSize``: the size asked for, else the aspect ratio's."""
        assert images.parse_request({"prompt": "x", **payload}, "generations").size == size


class TestCollect:
    def test_images_and_text_in_the_order_they_came(self) -> None:
        refusal = {
            "type": "message",
            "content": [{"type": "refusal", "refusal": "No."}, "junk", {"type": "other"}],
        }

        result = images.collect(
            [image_item(PNG_B64), "junk", message_item(" Done. "), refusal, image_item(None)]
        )

        assert [(image.data, image.mime_type) for image in result.images] == [
            (PNG_B64, "image/png")
        ]
        assert result.text == "Done. \nNo."

    def test_bytes_that_declare_nothing_are_taken_as_what_was_asked_for(self) -> None:
        """omp's fallback: the tool was asked for webp."""
        unknown = base64.b64encode(b"\x00" * 64).decode()

        (image,) = images.collect([image_item(unknown)]).images

        assert image.mime_type == "image/webp"

    @pytest.mark.parametrize(
        ("data", "mime"),
        [
            (PNG, "image/png"),
            (JPEG, "image/jpeg"),
            (WEBP, "image/webp"),
            (b"GIF89a" + b"\x00" * 58, "image/gif"),
            (b"plain text", None),
        ],
    )
    def test_the_media_type_is_read_off_the_first_bytes(
        self, data: bytes, mime: str | None
    ) -> None:
        assert images.sniff_mime_type(data) == mime
        assert images.sniff_base64_mime_type(base64.b64encode(data).decode()) == mime

    def test_an_encoded_response_without_images_has_no_description(self) -> None:
        assert set(images.encode_response(images.ImageResult(images=()))) == {"created", "data"}
