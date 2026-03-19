"""Bring-your-own-key: GET / PUT / DELETE /api/settings/llm-key.

**Why a transport and not respx.** The OpenAI SDK is built on `httpx2`, which
respx does not patch at all, so a respx route would match nothing and the test
would hit the real API. The MockTransport below is the same technique used for
the provider tests: assert the outgoing request, script the reply.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator

import httpx2
import pytest
from django.test import Client
from django.test.utils import override_settings

from cortex.api import settings as settings_module
from cortex.keys.service import build_key_service
from cortex.llm.validate import validate_openai_key
from cortex.models import User, UserLLMKey

pytestmark = pytest.mark.django_db

PATH = "/api/settings/llm-key"
JSON = "application/json"
REAL_KEY = "sk-live-abcdefghijklAb12"

Handler = Callable[[httpx2.Request], httpx2.Response]


def accepts(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"object": "list", "data": []})


def rejects(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        401,
        json={
            "error": {
                "message": "Incorrect API key provided: sk-live**********Ab12.",
                "type": "invalid_request_error",
            }
        },
    )


def unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("name or service not known")


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Handler], None]]:
    """Point the handler's validation call at a scripted OpenAI.

    The real `validate_openai_key` still runs — only its transport is swapped —
    so the status-to-error mapping under test is the production one.
    """
    installed: list[Handler] = [accepts]

    def validate(api_key: str, base_url: str = "") -> None:
        client = httpx2.Client(transport=httpx2.MockTransport(installed[0]))
        validate_openai_key(api_key, base_url, http_client=client)

    monkeypatch.setattr(settings_module, "validate_openai_key", validate)

    def install(handler: Handler) -> None:
        installed[0] = handler

    yield install


def put(client: Client, body: object, content_type: str = JSON) -> object:
    import json as jsonlib

    return client.put(PATH, data=jsonlib.dumps(body), content_type=content_type)


# ------------------------------------------------------------------- GET ----


def test_get_reports_the_provider_and_last_four(api_client: Client, user: User) -> None:
    build_key_service().save(user.id, "openai", REAL_KEY)

    response = api_client.get(PATH)

    assert response.status_code == 200
    assert response.json() == {"provider": "openai", "last4": "Ab12"}


def test_get_is_a_not_found_when_no_key_is_stored(api_client: Client) -> None:
    response = api_client.get(PATH)

    assert response.status_code == 404
    assert response.json() == {"error": "no llm key on file"}


def test_no_endpoint_ever_returns_the_key(api_client: Client, user: User) -> None:
    build_key_service().save(user.id, "openai", REAL_KEY)

    for body in (api_client.get(PATH).content, api_client.get("/api/auth/me").content):
        assert REAL_KEY.encode() not in body


# ------------------------------------------------------------------- PUT ----


def test_a_valid_key_is_stored_and_only_its_last_four_come_back(
    api_client: Client, user: User, provider: Callable[[Handler], None]
) -> None:
    response = put(api_client, {"provider": "openai", "key": REAL_KEY})

    assert response.status_code == 200
    assert response.json() == {"provider": "openai", "last4": "Ab12"}
    stored = UserLLMKey.objects.get(user_id=user.id)
    assert REAL_KEY.encode() not in bytes(stored.key_ciphertext)
    assert build_key_service().get(user.id) == ("openai", REAL_KEY)


def test_the_stored_key_is_replaced_on_a_second_put(
    api_client: Client, user: User, provider: Callable[[Handler], None]
) -> None:
    put(api_client, {"provider": "openai", "key": "sk-first-key-0000"})
    put(api_client, {"provider": "openai", "key": REAL_KEY})

    assert UserLLMKey.objects.filter(user_id=user.id).count() == 1
    assert build_key_service().get(user.id) == ("openai", REAL_KEY)


def test_a_missing_content_type_is_unsupported_media_type(api_client: Client) -> None:
    response = put(api_client, {"provider": "openai", "key": REAL_KEY}, content_type="text/plain")

    assert response.status_code == 415
    assert response.json() == {"error": "content-type must be application/json"}


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"provider": "gemini", "key": "k"}, 422, "gemini support is coming soon"),
        ({"provider": "anthropic", "key": "k"}, 422, "provider must be one of: openai, gemini"),
        ({"key": "k"}, 422, "provider must be one of: openai, gemini"),
        ({"provider": "openai", "key": "   "}, 422, "key is required"),
        ({"provider": "openai"}, 422, "key is required"),
    ],
)
def test_the_rejection_table(
    api_client: Client, body: dict[str, str], status: int, message: str
) -> None:
    response = put(api_client, body)

    assert response.status_code == status
    assert response.json() == {"error": message}
    assert not UserLLMKey.objects.exists()


def test_a_provider_rejection_surfaces_its_own_reason_verbatim(
    api_client: Client, provider: Callable[[Handler], None]
) -> None:
    """The provider's words about the user's own key: safe to return, because
    the alternative is "invalid key" and no way to tell why."""
    provider(rejects)

    response = put(api_client, {"provider": "openai", "key": "sk-wrong"})

    assert response.status_code == 422
    assert response.json() == {"error": "Incorrect API key provided: sk-live**********Ab12."}
    assert not UserLLMKey.objects.exists()


def test_an_unreachable_provider_is_a_bad_gateway(
    api_client: Client, provider: Callable[[Handler], None]
) -> None:
    """The check failed, which says nothing about the key."""
    provider(unreachable)

    response = put(api_client, {"provider": "openai", "key": REAL_KEY})

    assert response.status_code == 502
    assert response.json() == {
        "error": "could not reach the provider to validate the key — try again"
    }
    assert not UserLLMKey.objects.exists()


def test_the_key_never_reaches_a_log_record(
    api_client: Client,
    provider: Callable[[Handler], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        provider(accepts)
        put(api_client, {"provider": "openai", "key": REAL_KEY})
        provider(rejects)
        put(api_client, {"provider": "openai", "key": REAL_KEY})
        provider(unreachable)
        put(api_client, {"provider": "openai", "key": REAL_KEY})

    for record in caplog.records:
        assert REAL_KEY not in record.getMessage()
        assert REAL_KEY not in str(record.args)


@override_settings(OPENAI_BASE_URL="")
def test_validation_lists_models_which_costs_no_tokens() -> None:
    """The cheapest call the provider offers, which is what makes validating at
    paste time affordable."""
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return accepts(request)

    validate_openai_key(REAL_KEY, http_client=httpx2.Client(transport=httpx2.MockTransport(record)))

    assert seen[0].url.path.endswith("/models")
    assert seen[0].method == "GET"
    assert seen[0].headers["authorization"] == f"Bearer {REAL_KEY}"


def test_a_non_rejecting_status_is_not_a_verdict_on_the_key() -> None:
    """A 500 means the check failed; only 401/403 say anything about the key."""
    from openai import APIStatusError

    def broken(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": "upstream on fire"}})

    with pytest.raises(APIStatusError):
        validate_openai_key(
            REAL_KEY, http_client=httpx2.Client(transport=httpx2.MockTransport(broken))
        )


# ---------------------------------------------------------------- DELETE ----


def test_delete_removes_the_stored_key(api_client: Client, user: User) -> None:
    build_key_service().save(user.id, "openai", REAL_KEY)

    response = api_client.delete(PATH)

    assert response.status_code == 204
    assert not UserLLMKey.objects.exists()


def test_delete_is_a_not_found_when_nothing_was_stored(api_client: Client) -> None:
    response = api_client.delete(PATH)

    assert response.status_code == 404
    assert response.json() == {"error": "no llm key on file"}


def test_one_users_key_is_not_another_users(
    api_client: Client, other_client: Client, other_user: User
) -> None:
    build_key_service().save(other_user.id, "openai", REAL_KEY)

    assert api_client.get(PATH).status_code == 404
    assert other_client.get(PATH).status_code == 200
