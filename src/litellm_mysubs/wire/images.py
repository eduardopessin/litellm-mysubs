"""OpenAI Images ⇄ the hosted ``image_generation`` tool, so ``/v1/images/*`` reaches Codex.

The ChatGPT subscription has no Images endpoint. What it has is the ``image_generation``
tool of the Responses API: a chat model — the *carrier* — is asked to call it, and the
picture comes back as an ``image_generation_call`` output item whose ``result`` is the
base64 of the file. omp generates its images that way (``images/openai-hosted.ts``), and
serves the Images API from the result (``providers/images-server.ts``). This module is the
port of both, reduced to the shapes: the request an Images client sent becomes the carrier
turn, and the carrier's output becomes the Images response.

The carrier is the model the client names. omp's gateway refuses a Codex model on this
route because it cannot tell which chat model should carry the call; here the deployment
the client asked for *is* a Codex chat model, so there is nothing to resolve.

Nothing here knows about LiteLLM or the transport: `images.py` owns both.
"""

from __future__ import annotations

import base64
import binascii
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

ImageRequestKind = Literal["generations", "edits"]

# omp: images/openai-hosted.ts :: IMAGE_SYSTEM_INSTRUCTION
IMAGE_SYSTEM_INSTRUCTION: Final = (
    "You are an AI image generator. Generate images based on user descriptions. "
    "Focus on creating high-quality, visually appealing images that match the user's request."
)

#: What omp asks the tool for (``output_format: "webp"``), and so what a client that does
#: not name a format gets. The response says which format the bytes are in.
DEFAULT_OUTPUT_FORMAT: Final = "webp"

#: Images API fields that are options of the tool under the same name and with the same
#: values. A client that sets one gets it on the tool; omp's own request has no slot for
#: them (its ``ImageGenerationRequest`` carries a prompt, input images and a size).
TOOL_OPTIONS: Final[tuple[str, ...]] = ("quality", "background", "output_format")

_DATA_URL: Final = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)
_BASE64: Final = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")

#: The values the Images response declares for each field (`openai.types.ImagesResponse`).
#: The upstream's own are passed on only when they are one of these: the response model
#: validates them, and a size the SDK does not know must not cost the client its image.
_RESPONSE_VALUES: Final[dict[str, tuple[str, ...]]] = {
    "size": ("1024x1024", "1024x1536", "1536x1024"),
    "quality": ("low", "medium", "high"),
    "background": ("transparent", "opaque"),
}
_FORMAT_OF_MIME: Final[dict[str, str]] = {
    "image/png": "png",
    "image/webp": "webp",
    "image/jpeg": "jpeg",
}


class ImageRequestError(ValueError):
    """A request this route cannot serve as asked: the client's to fix, so a 400."""


@dataclass(frozen=True, slots=True)
class InputImage:
    """An image the client sent to be edited: base64 and its media type."""

    data: str
    mime_type: str


@dataclass(frozen=True, slots=True)
class ImageRequest:
    """omp's ``ImageGenerationRequest`` (``images/types.ts``), as far as this route reads."""

    prompt: str
    input_images: tuple[InputImage, ...] = ()
    size: str | None = None
    #: `TOOL_OPTIONS` the client set, as it set them.
    options: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GeneratedImage:
    """omp's ``GeneratedImage``: the file as base64, and what was said about it."""

    data: str
    mime_type: str
    revised_prompt: str | None = None
    #: What the upstream reports for this image (`size`, `quality`, `background`).
    reported: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ImageResult:
    """omp's ``ImageGenerationResult``, without the usage the reader keeps on the turn."""

    images: tuple[GeneratedImage, ...]
    #: What the carrier said instead of, or beside, the image: a refusal, usually.
    text: str = ""


# -- inbound: omp's `parseRequest` -----------------------------------------------


def sniff_mime_type(data: bytes) -> str | None:
    """The media type a file's first bytes declare, for the formats the tool writes.

    omp reads it with ``parseImageMetadata`` (pi-utils), which knows more formats; these
    are the ones ``output_format`` can name, plus GIF for an image a client uploads.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


# omp: images/shared.ts :: sniffBase64ImageMimeType
def sniff_base64_mime_type(data: str) -> str | None:
    """The media type of a base64 image, read from its header only: 64 characters decode
    to 48 bytes, past every magic number, so a multi-megabyte image is not decoded whole
    just to be labelled."""
    try:
        return sniff_mime_type(base64.b64decode(data[:64], validate=False))
    except (binascii.Error, ValueError):
        return None


# omp: images/shared.ts :: toDataUrl
def to_data_url(image: InputImage) -> str:
    return f"data:{image.mime_type};base64,{image.data}"


def _from_bytes(data: bytes, declared: object = None) -> InputImage:
    mime = declared if isinstance(declared, str) and declared else sniff_mime_type(data)
    return InputImage(base64.b64encode(data).decode("ascii"), mime or "image/png")


# omp: providers/images-server.ts :: decodeInputReference
def _input_image(value: object) -> InputImage:
    """One input image, in any shape it reaches this route in.

    A JSON body carries a data URL or bare base64, alone or under ``url`` /
    ``image_url.url`` (omp's ``decodeInputReference``). A multipart upload arrives from
    the proxy as a file object, and from a library caller as bytes or the SDK's
    ``(filename, content, content_type)`` tuple (omp's ``parseMultipart``).
    """
    if isinstance(value, bytes | bytearray | memoryview):
        return _from_bytes(bytes(value))
    if isinstance(value, tuple) and len(value) >= 2:
        image = _input_image(value[1])
        declared = value[2] if len(value) > 2 else None
        return InputImage(image.data, declared) if isinstance(declared, str) and declared else image
    read = getattr(value, "read", None)
    if callable(read):
        getvalue = getattr(value, "getvalue", None)
        content = getvalue() if callable(getvalue) else read()
        if not isinstance(content, bytes | bytearray):
            raise ImageRequestError("images: image must be a file part")
        return _from_bytes(bytes(content), getattr(value, "content_type", None))
    raw: object = value
    if isinstance(value, Mapping):
        raw = value.get("url")
        nested = value.get("image_url")
        if raw is None and isinstance(nested, Mapping):
            raw = nested.get("url")
    if not isinstance(raw, str) or not raw:
        raise ImageRequestError("images: input image must be base64 or a data URL")
    if match := _DATA_URL.match(raw):
        return InputImage(match.group(2), match.group(1) or "image/png")
    if _BASE64.match(raw):
        return InputImage(raw, sniff_base64_mime_type(raw) or "image/png")
    raise ImageRequestError(
        "images: input image URLs are not supported; send a data URL or base64 bytes"
    )


def _optional_string(payload: Mapping[str, Any], name: str) -> str | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ImageRequestError(f"images: {name} must be a non-empty string")
    return value


# omp: images/shared.ts :: resolveOpenAIImageSize
def resolve_size(aspect_ratio: str | None, size: str | None) -> str | None:
    """The tool's ``size``: the one asked for, else the one for the aspect ratio."""
    if size:
        return size
    if aspect_ratio == "1:1":
        return "1024x1024"
    if aspect_ratio in ("3:4", "9:16"):
        return "1024x1536"
    if aspect_ratio in ("4:3", "16:9"):
        return "1536x1024"
    return None


# omp: providers/images-server.ts :: parseRequest
def parse_request(payload: Mapping[str, Any], kind: ImageRequestKind) -> ImageRequest:
    """An Images API request as the carrier turn's inputs, or `ImageRequestError`.

    What this route cannot do is refused, as omp refuses it, instead of being answered
    with something else: a streamed response, and a URL in place of the bytes (nothing
    here hosts the file). Two refusals are ours:

    - ``n`` above 1. omp validates the count and then makes one tool call whatever it
      says; a client that asked for four images and got one was not told.
    - ``mask``. omp's multipart parser does not read it, so the edit would run over the
      whole image while the client believes it was confined.
    """
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ImageRequestError("images: prompt must be a non-empty string")
    if payload.get("stream") in (True, "true"):
        raise ImageRequestError("images: streaming image responses are not supported")
    if payload.get("response_format") not in (None, "b64_json"):
        raise ImageRequestError(
            'images: response_format must be "b64_json"; URL responses are not supported'
        )
    count = payload.get("n")
    if isinstance(count, str) and count.isdigit():
        # A multipart field: omp's `parseMultipart` reads the digits the same way.
        count = int(count)
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ImageRequestError("images: n must be a positive integer")
        if count > 1:
            raise ImageRequestError("images: n must be 1; one request generates one image")
    if payload.get("mask") is not None:
        raise ImageRequestError("images: mask is not supported")

    references: object = None
    for name in ("input_references", "images", "image"):
        if payload.get(name) is not None:
            references = payload[name]
            break
    values: Sequence[object]
    if references is None:
        values = ()
    elif isinstance(references, list):
        values = references
    else:
        values = (references,)
    if kind == "edits" and not values:
        raise ImageRequestError("images: image edit requires at least one input image")

    size_name = "size" if payload.get("image_size") is None else "image_size"
    options = {
        name: value for name in TOOL_OPTIONS if (value := _optional_string(payload, name))
    }
    return ImageRequest(
        prompt=prompt,
        input_images=tuple(_input_image(value) for value in values),
        size=resolve_size(
            _optional_string(payload, "aspect_ratio"), _optional_string(payload, size_name)
        ),
        options=options,
    )


# -- the carrier turn: omp's `generateHostedImage` ---------------------------------


# omp: images/openai-hosted.ts :: generateHostedImage
def hosted_tool(request: ImageRequest) -> dict[str, Any]:
    """The ``image_generation`` tool the carrier is made to call.

    No ``model``: a chat model generating on its own lets the host pick the image model,
    and the Codex backend substitutes its own whatever is asked.
    """
    tool: dict[str, Any] = {
        "type": "image_generation",
        "action": "edit" if request.input_images else "generate",
        "output_format": DEFAULT_OUTPUT_FORMAT,
    }
    if request.size:
        tool["size"] = request.size
    tool.update(request.options)
    return tool


#: What makes the carrier call the tool instead of answering in prose.
HOSTED_TOOL_CHOICE: Final[Mapping[str, str]] = {"type": "image_generation"}


# omp: images/openai-hosted.ts :: generateHostedImage
def to_chat_messages(request: ImageRequest) -> list[dict[str, Any]]:
    """The carrier turn as the canonical list the Codex builder consumes: omp's
    instruction as the system prompt, then the prompt and the images to edit."""
    content: list[dict[str, Any]] = [{"type": "input_text", "text": request.prompt}]
    content.extend(
        {"type": "input_image", "detail": "auto", "image_url": to_data_url(image)}
        for image in request.input_images
    )
    return [
        {"role": "system", "content": IMAGE_SYSTEM_INSTRUCTION},
        {"role": "user", "content": content},
    ]


# -- outbound: omp's `collectResponse` and `encodeResponse` ------------------------


# omp: images/openai-hosted.ts :: collectResponse
def collect(output: Sequence[object]) -> ImageResult:
    """The images and the text among a response's output items."""
    images: list[GeneratedImage] = []
    texts: list[str] = []
    for item in output:
        if not isinstance(item, Mapping):
            continue
        result = item.get("result")
        if item.get("type") == "image_generation_call" and isinstance(result, str) and result:
            revised = item.get("revised_prompt")
            images.append(
                GeneratedImage(
                    data=result,
                    mime_type=sniff_base64_mime_type(result) or "image/webp",
                    revised_prompt=revised if isinstance(revised, str) and revised else None,
                    reported={
                        name: value
                        for name in _RESPONSE_VALUES
                        if isinstance(value := item.get(name), str)
                    },
                )
            )
        if item.get("type") == "message":
            content = item.get("content")
            for part in content if isinstance(content, list) else ():
                if not isinstance(part, Mapping):
                    continue
                key = {"output_text": "text", "refusal": "refusal"}.get(str(part.get("type")))
                if key and isinstance(part.get(key), str) and part[key]:
                    texts.append(part[key])
    return ImageResult(images=tuple(images), text="\n".join(texts).strip())


# omp: providers/images-server.ts :: encodeResponse
def encode_response(result: ImageResult) -> dict[str, Any]:
    """The Images API response body, without its usage.

    Besides omp's ``created`` and ``data``, the fields the Images API describes the file
    with: ``output_format`` read off the bytes themselves, and the size, quality and
    background the upstream reported — it may not have honoured what was asked.
    """
    body: dict[str, Any] = {
        "created": int(time.time()),
        "data": [
            {
                "b64_json": image.data,
                **({"revised_prompt": image.revised_prompt} if image.revised_prompt else {}),
            }
            for image in result.images
        ],
    }
    if result.images:
        first = result.images[0]
        if output_format := _FORMAT_OF_MIME.get(first.mime_type):
            body["output_format"] = output_format
        for name, allowed in _RESPONSE_VALUES.items():
            if first.reported.get(name) in allowed:
                body[name] = first.reported[name]
    return body


__all__ = [
    "DEFAULT_OUTPUT_FORMAT",
    "HOSTED_TOOL_CHOICE",
    "IMAGE_SYSTEM_INSTRUCTION",
    "GeneratedImage",
    "ImageRequest",
    "ImageRequestError",
    "ImageRequestKind",
    "ImageResult",
    "InputImage",
    "collect",
    "encode_response",
    "hosted_tool",
    "parse_request",
    "resolve_size",
    "sniff_base64_mime_type",
    "sniff_mime_type",
    "to_chat_messages",
    "to_data_url",
]
