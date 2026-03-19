"""LLM provider contract, the OpenAI implementation, and the scripted fake.

Importing names here rather than from the submodules keeps the rest of the
codebase on one import line and makes the package boundary the thing that is
depended on — which is what lets the provider be swapped without touching a
caller.
"""

from cortex.llm.errors import safe_error_message
from cortex.llm.factory import build_provider
from cortex.llm.fake import FakeProvider, FakeProviderError, ProviderStep, RecordedCall
from cortex.llm.openai_provider import (
    DEFAULT_BASE_URL,
    MAX_RETRIES,
    REQUEST_TIMEOUT,
    OpenAIProvider,
    ProviderError,
    json_or_empty,
)
from cortex.llm.provider import (
    Message,
    Provider,
    Request,
    Response,
    Role,
    Schema,
    ToolCall,
    ToolDef,
)
from cortex.llm.validate import (
    VALIDATE_TIMEOUT,
    KeyValidationError,
    validate_openai_key,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "MAX_RETRIES",
    "REQUEST_TIMEOUT",
    "VALIDATE_TIMEOUT",
    "FakeProvider",
    "FakeProviderError",
    "KeyValidationError",
    "Message",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "ProviderStep",
    "RecordedCall",
    "Request",
    "Response",
    "Role",
    "Schema",
    "ToolCall",
    "ToolDef",
    "build_provider",
    "json_or_empty",
    "safe_error_message",
    "validate_openai_key",
]
