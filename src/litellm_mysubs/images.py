"""The Images routes, served from the ChatGPT subscription.

    /v1/images/generations  ->  dispatch_images("generations", ...)
    /v1/images/edits        ->  dispatch_images("edits", ...)

A fourth dialect beside the three in `routes.py`, and the only one that is not a
conversation: an Images client names a model and a prompt and gets a file back. Codex
serves it through the hosted ``image_generation`` tool, which a chat model — the one the
client named — is made to call (`wire/images.py`, omp's ``images/openai-hosted.ts``).

The plugin already let that tool through to the backend (`codex.HOSTED_TOOL_TYPES`), and
the backend ran it; what came back was read into the turn's native items and dropped
there, since the canonical chat chunk has no slot for a file. Measured through the live
gateway before this existed: ``/v1/responses`` with the tool answered 200 with an empty
``output`` after 13 s, the output tokens counted; ``/v1/images/generations`` answered 400,
the name of a subscription model not being an image model LiteLLM knows.

Only Codex is served. A model of another subscription is refused instead of being handed
to LiteLLM's native path, which has no credential for it and would answer 401.

The request goes out exactly as a chat turn does — same token, session identity, headers
and transport, replay gate included (`transport/replay.py` already counts an
``image_generation_call`` with a result as delivered output) — so every fix on that path
holds here. Only the reader is separate, because what is read is not a conversation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import uuid
from typing import Any, Final

import litellm
from litellm.litellm_core_utils.rules import Rules
from litellm.types.utils import ModelResponseStream

from .credentials.store import ProviderId
from .observability import (
    TRANSLATED_ERRORS,
    _cost_identity,
    _logged,
    _stamp_logging_identity,
)
from .routes import _drive, _raise_translated, _record_failure
from .specs import _codex_spec, _transport
from .turns import _TERMINAL_EVENTS, StreamError, _codex_stream_error, _litellm_usage, _Turn
from .wire import codex, images
from .wire.usage import Usage, codex_usage

#: How much of the carrier's own words go into the error when it answered without an image.
_REFUSAL_TEXT_LIMIT: Final = 500

#: The LiteLLM call each request kind is logged as.
_CALL_TYPES: Final[dict[str, str]] = {"generations": "aimage_generation", "edits": "aimage_edit"}


class NoImageError(StreamError):
    """The carrier's turn finished without an image.

    omp answers this with 200 and an empty ``data`` (`encodeResponse` maps whatever
    `collectResponse` found). An Images client indexes ``data[0]``, so here it is a
    failure with the reason in it. When the model said something instead — a refusal —
    the request is the client's to change, and asking again would spend the subscription
    on the same answer: 400. With nothing at all, the upstream failed: 502.
    """


# omp: images/openai-hosted.ts :: parseSse
class _HostedImageReader:
    """Collects the output items of a carrier turn; `routes._Reader`, so `_drive` runs it.

    As omp's ``parseSse``: the items each ``output_item.done`` delivered stand in for a
    terminal response that does not repeat its ``output`` — which is how the Codex
    backend ends a chat turn (`tests/test_responses_stream_real.py`). The usage the
    terminal event reports lands on the turn, so a turn that then fails still knows what
    it cost.
    """

    __slots__ = ("_completed", "_items", "_turn", "done")

    def __init__(self, turn: _Turn) -> None:
        self._turn = turn
        self._items: list[dict[str, Any]] = []
        self._completed: list[Any] = []
        self.done = False

    def feed(self, event: dict[str, Any]) -> list[ModelResponseStream]:
        kind = event.get("type")
        if kind in ("error", "response.failed"):
            raise _codex_stream_error(event)
        if kind == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict):
                self._items.append(item)
        elif kind in _TERMINAL_EVENTS:
            self.done = True
            response = event.get("response")
            response = response if isinstance(response, dict) else {}
            output = response.get("output")
            self._completed = output if isinstance(output, list) else []
            usage = response.get("usage")
            if isinstance(usage, dict):
                self._turn.usage_meta = usage
                self._turn.usage = codex_usage(usage)
        return []

    def close(self) -> list[ModelResponseStream]:
        """Nothing to flush. A stream cut before its terminal event is not failed here,
        as omp does not fail it: an image that already arrived whole is the answer, and
        one that did not is `NoImageError`."""
        return []

    def result(self) -> images.ImageResult:
        """omp prefers the terminal ``output`` whenever it has any item. Here it is
        preferred when it has an *image*: a terminal response that listed its items
        without their payload would otherwise hide the file ``output_item.done`` carried."""
        completed = images.collect(self._completed)
        return completed if completed.images else images.collect(self._items)


def _no_image(reader: _HostedImageReader, result: images.ImageResult) -> NoImageError:
    if result.text:
        text = result.text
        if len(text) > _REFUSAL_TEXT_LIMIT:
            text = f"{text[:_REFUSAL_TEXT_LIMIT]}…"
        return NoImageError(f"The model answered without an image: {text}", status=400)
    if not reader.done:
        return NoImageError("Codex stream ended before terminal completion event")
    return NoImageError("Codex response carried no image")


def _image_usage(usage: Usage) -> Any:
    """The turn's usage in the Images API's counters.

    The carrier reports its own tokens, with no split between text and image, so the
    input is all declared as text; nothing here can say otherwise.
    """
    from litellm.types.utils import ImageUsage, ImageUsageInputTokensDetails

    return ImageUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        input_tokens_details=ImageUsageInputTokensDetails(
            image_tokens=0, text_tokens=usage.prompt_tokens
        ),
    )


def _stamp_cost(response: Any, usage: Usage, model: str, kwargs: dict[str, Any]) -> None:
    """Prices the carrier's tokens under the wire identity, where the spend row reads it.

    `observability._stamp_cost` prices the response object, and an `ImageResponse` is
    priced per image against an image model's rate — there is none for a chat model, so
    the row would say the turn was free. What the subscription spent is the carrier's
    tokens (omp: ``calculateCost(model, result.usage)``), priced as `_record_failed_usage`
    prices a failed turn's. A model with no rate leaves the cost unset, as there.
    """
    details = getattr(kwargs.get("litellm_logging_obj"), "model_call_details", None)
    if not isinstance(details, dict):
        return
    cost_model, cost_provider = _cost_identity(model, kwargs)
    if cost_model == model:
        return
    with contextlib.suppress(Exception):
        cost = float(
            litellm.completion_cost(
                completion_response=litellm.ModelResponse(
                    model=cost_model, usage=_litellm_usage(usage)
                ),
                model=cost_model,
                custom_llm_provider=cost_provider,
            )
        )
        if cost:
            details["response_cost"] = cost
            response._hidden_params["response_cost"] = cost


def _with_logging_obj(kind: images.ImageRequestKind, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The kwargs with a logging object in them, made here when the caller brought none.

    Current proxies build one in the Images endpoints and pass it down. LiteLLM 1.101.0
    builds it for edits only: for generations it is left to the `@client` wrapper around
    `litellm.aimage_generation`, which a request served here never reaches — measured, a
    generation answered 200 and left no spend row. `function_setup` is what both the
    wrapper and the newer endpoint call, so the row is the one they would have produced.

    Best effort, as `_logged` is: a turn is not refused because it could not be logged.
    """
    if kwargs.get("litellm_logging_obj") is not None:
        return kwargs
    with contextlib.suppress(Exception):
        logging_obj, prepared = litellm.utils.function_setup(
            original_function=_CALL_TYPES[kind],
            rules_obj=Rules(),
            start_time=datetime.datetime.now(),
            is_async_call=True,
            # The wrapper mints the id before calling it, and it reads the id unguarded.
            **{"litellm_call_id": str(uuid.uuid4()), **kwargs},
        )
        return {**prepared, "litellm_logging_obj": logging_obj}
    return kwargs


# omp: images/openai-hosted.ts :: generateHostedImage
async def _hosted_image(model: str, request: images.ImageRequest, kwargs: dict[str, Any]) -> Any:
    """One carrier turn, and the Images response made of what it returned.

    ``tool_choice`` is set on the built body rather than passed through
    `codex.build_request_body`: that one maps a *client's* choice, and only onto a
    function the request offers (omp's ``normalizeCodexToolChoice``). This choice is the
    route's own, and omp's hosted request writes it the same way.
    """
    from litellm.types.utils import ImageResponse

    spec = await _codex_spec(
        model, images.to_chat_messages(request), {"tools": [images.hosted_tool(request)]}
    )
    spec = dataclasses.replace(
        spec, body={**spec.body, "tool_choice": dict(images.HOSTED_TOOL_CHOICE)}
    )
    turn = _Turn()
    reader = _HostedImageReader(turn)
    try:
        await _drive(_transport().stream(spec), reader)
        result = reader.result()
        if not result.images:
            raise _no_image(reader, result)
    except Exception as error:
        _record_failure(turn, error, model, kwargs)
        raise
    usage = turn.usage or Usage()
    response = ImageResponse(**images.encode_response(result), usage=_image_usage(usage))
    _stamp_cost(response, usage, model, kwargs)
    return response


async def dispatch_images(
    kind: images.ImageRequestKind, *, provider: ProviderId | None = None, **kwargs: Any
) -> Any:
    """The Images counterpart of `routes.dispatch`; ``None`` means "not mine".

    A model this plugin declares for another subscription is refused here: Claude Max has
    no image generation, and Antigravity's (omp's ``images/google-antigravity.ts``) is not
    ported. Falling through would send the request to LiteLLM's native client with no
    credential.
    """
    model = str(kwargs.get("model") or "")
    is_codex = provider == "openai-codex" or (provider is None and codex.is_codex_model(model))
    if not is_codex and provider is None:
        return None

    kwargs = _with_logging_obj(kind, kwargs)
    _stamp_logging_identity(model, kwargs)
    _, family = _cost_identity(model, kwargs)
    if not is_codex:
        # Worded as omp's gateway words it (`auth-gateway/routes/images.ts`).
        raise litellm.exceptions.BadRequestError(
            message=f"Model {model} does not support image generation",
            model=model,
            llm_provider=family,
        )
    try:
        request = images.parse_request(kwargs, kind)
    except images.ImageRequestError as error:
        raise litellm.exceptions.BadRequestError(
            message=str(error), model=model, llm_provider=family
        ) from error
    try:
        return await _logged(_hosted_image(model, request, kwargs), kwargs)
    except TRANSLATED_ERRORS as error:
        _raise_translated(error, model, kwargs)
