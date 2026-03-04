"""The OpenAI-backed `Provider`.

Ports `internal/llm/openai.go`. `generate`, `generate_with_tools` and
`generate_structured` are one code path that differs only in whether tool
definitions or a response-format schema are attached — the same shape the Go
version has, and for the same reason: three near-identical request builders is
three places for a header, a timeout or a usage field to drift.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, cast

import httpx2
from openai import OpenAI

from cortex.llm.provider import (
    Message,
    Provider,
    Request,
    Response,
    Schema,
    ToolCall,
    ToolDef,
)

logger = logging.getLogger(__name__)

# The public API endpoint, used when no base URL is configured.
DEFAULT_BASE_URL = "https://api.openai.com/v1"

# The transport-level backstop for a single provider call. Deliberately looser
# than any per-call budget the agent loop imposes: this exists to stop a hung
# connection occupying a worker forever, not to bound a slow-but-working model.
REQUEST_TIMEOUT = 120.0

# One retry, not the SDK's default of two. Every call here is paid, and the
# agent loop already treats a provider failure as a terminal run rather than
# something to grind on — see the orchestrator's failure path.
MAX_RETRIES = 1


class ProviderError(Exception):
    """A request this provider could not build or a response it could not read.

    Distinct from the SDK's own errors, which `safe_error_message` classifies:
    this one is our bug (an unknown role, a schema that is not an object), not
    the upstream's.
    """


class OpenAIProvider:
    """A `Provider` backed by the OpenAI chat-completions and embeddings APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "",
        default_model: str = "",
        embedding_model: str = "",
        http_client: httpx2.Client | None = None,
    ) -> None:
        # The base URL is always passed explicitly. Left to itself the SDK reads
        # OPENAI_BASE_URL from the environment, and the Makefile exports every
        # key in .env — so a present-but-empty OPENAI_BASE_URL would silently
        # leave the client pointed at nothing.
        self._default_model = default_model
        self._embedding_model = embedding_model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url or DEFAULT_BASE_URL,
            timeout=REQUEST_TIMEOUT,
            max_retries=MAX_RETRIES,
            http_client=http_client,
        )

    # ------------------------------------------------------------- generate --

    def generate(self, req: Request) -> Response:
        return self._complete(req, tools=(), schema=None)

    def generate_with_tools(self, req: Request, tools: Sequence[ToolDef]) -> Response:
        return self._complete(req, tools=tools, schema=None)

    def generate_structured(self, req: Request, schema: Schema) -> Response:
        """Produce a completion constrained to a JSON Schema.

        Strict mode is requested rather than merely asking for JSON in the
        prompt: the caller (the citation pass) decodes the result into a fixed
        shape, and a model that wraps its JSON in prose or renames a field turns
        a recoverable step into a parse error. Strict mode makes the provider
        enforce the shape server-side.
        """
        return self._complete(req, tools=(), schema=schema)

    def _complete(
        self, req: Request, *, tools: Sequence[ToolDef], schema: Schema | None
    ) -> Response:
        params: dict[str, Any] = {
            "model": req.model or self._default_model,
            "messages": self._build_messages(req),
        }
        if req.max_tokens > 0:
            params["max_tokens"] = req.max_tokens
        if tools:
            params["tools"] = _tool_params(tools)
        if schema is not None:
            params["response_format"] = _response_format(schema)

        completion = self._client.chat.completions.create(**params)
        if not completion.choices:
            raise ProviderError("openai: chat completion returned no choices")

        message = completion.choices[0].message
        usage = completion.usage
        calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            # Custom (non-function) tool calls are not part of Cortex's tool
            # protocol. Skipping one is better than surfacing a call the
            # registry cannot execute.
            if getattr(call, "type", "function") != "function":
                continue
            function = getattr(call, "function", None)
            if function is None:
                continue
            calls.append(
                ToolCall(id=call.id, name=function.name, arguments=function.arguments or "")
            )

        return Response(
            text=message.content or "",
            tool_calls=tuple(calls),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    def _build_messages(self, req: Request) -> list[dict[str, Any]]:
        """Convert the provider-agnostic request into SDK message params.

        The system prompt goes first when one is set — position is not
        decoration for chat models, it is what makes it the system prompt.
        """
        out: list[dict[str, Any]] = []
        if req.system:
            out.append({"role": "system", "content": req.system})
        for index, message in enumerate(req.messages):
            match message.role:
                case "system" | "user":
                    out.append({"role": message.role, "content": message.content})
                case "assistant":
                    out.append(_assistant_message(message))
                case "tool":
                    out.append(
                        {
                            "role": "tool",
                            "content": message.content,
                            "tool_call_id": message.tool_call_id,
                        }
                    )
                case _:
                    raise ProviderError(
                        f"openai: message {index} has unknown role {message.role!r}"
                    )
        return out

    # ---------------------------------------------------------------- embed --

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in input order."""
        inputs = list(texts)
        if not inputs:
            return []

        response = self._client.embeddings.create(model=self._embedding_model, input=inputs)
        if len(response.data) != len(inputs):
            raise ProviderError(
                f"openai: embeddings: got {len(response.data)} vectors for {len(inputs)} inputs"
            )

        # The API may return embeddings out of order; `index` says where each
        # one belongs. Trusting arrival order would silently pair chunks with
        # the wrong vectors, which reads later as "retrieval is bad" rather than
        # as a bug.
        vectors: list[list[float]] = [[] for _ in inputs]
        for item in response.data:
            if item.index < 0 or item.index >= len(vectors):
                raise ProviderError(f"openai: embeddings: index {item.index} out of range")
            vectors[item.index] = list(item.embedding)
        return vectors


def _assistant_message(message: Message) -> dict[str, Any]:
    """Rebuild an assistant turn, carrying any tool calls it made.

    The model has to see its own prior requests alongside the tool results, or
    the results are a set of answers to questions it has no record of asking.
    """
    if not message.tool_calls:
        return {"role": "assistant", "content": message.content}
    return {
        "role": "assistant",
        # None rather than "": the API rejects an assistant turn that carries
        # both tool calls and an empty string content on some models.
        "content": message.content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ],
    }


def _tool_params(tools: Sequence[ToolDef]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def _response_format(schema: Schema) -> dict[str, Any]:
    if not schema.name:
        raise ProviderError("openai: structured output requires a schema name")
    if not isinstance(schema.definition, dict):
        raise ProviderError(f"openai: schema {schema.name!r} is not a JSON Schema object")
    json_schema: dict[str, Any] = {
        "name": schema.name,
        "schema": schema.definition,
        "strict": True,
    }
    if schema.description:
        json_schema["description"] = schema.description
    return {"type": "json_schema", "json_schema": json_schema}


def json_or_empty(raw: str) -> dict[str, Any]:
    """Decode model-produced arguments, falling back to an empty object.

    Model arguments are raw text: an invalid or empty blob has to become valid
    JSON somewhere before it is stored as jsonb, and doing it once here keeps
    every call site from inventing its own fallback.
    """
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return cast(dict[str, Any], decoded) if isinstance(decoded, dict) else {}


def _implements_provider(provider: OpenAIProvider) -> Provider:
    """The Python equivalent of Go's `var _ Provider = (*OpenAI)(nil)`.

    A structural protocol is only checked where something is assigned to it, so
    without this line a signature could drift away from `Provider` and nothing
    would notice until a caller broke at runtime. mypy checks this assignment on
    every run.
    """
    return provider
