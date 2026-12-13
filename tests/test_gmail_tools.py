"""The Gmail client's scope pin, the two read tools, and the OAuth token source."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pytest

from cortex.tools.base import InvalidArgumentError
from cortex.tools.gmail import (
    MAX_SEARCH_RESULTS,
    Credentials,
    GmailClient,
    Token,
    TokenSource,
    new_tools,
)
from cortex.tools.gmail.client import SCOPE_CONTRADICTED, SCOPE_REQUIRED

BASE = "https://gmail.test"
TOKEN_URL = "https://oauth2.test/token"
MESSAGES = "/gmail/v1/users/me/messages"
SCOPE = "label:vantage-labs"


class StaticTokens:
    """A `TokenProvider` that never refreshes."""

    def __init__(self, value: str = "access-token") -> None:
        self.value = value

    def access_token(self) -> str:
        return self.value


class Mailbox:
    """A mock Gmail: a list endpoint over `ids`, and one message per id."""

    def __init__(
        self,
        *,
        ids: list[str] | None = None,
        messages: dict[str, dict[str, Any]] | None = None,
        pages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.ids = ids if ids is not None else list(messages or {})
        self.messages = messages or {}
        self.pages = pages
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == MESSAGES:
            if self.pages is not None:
                index = len([r for r in self.requests if r.url.path == MESSAGES]) - 1
                return httpx.Response(200, json=self.pages[index])
            return httpx.Response(200, json={"messages": [{"id": i} for i in self.ids]})
        message_id = path.rsplit("/", 1)[-1]
        if message_id not in self.messages:
            return httpx.Response(
                404,
                json={
                    "error": {"status": "NOT_FOUND", "message": "Requested entity was not found."}
                },
            )
        return httpx.Response(200, json=self.messages[message_id])

    def list_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == MESSAGES]


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def message_json(
    message_id: str,
    *,
    subject: str = "Delivery date",
    sender: str = "ops@vendor.example",
    recipient: str = "team@vantage.example",
    snippet: str = "The June shipment slips by two weeks",
    internal_date: str = "1717243800000",
    body: str | None = None,
    html: str | None = None,
) -> dict[str, Any]:
    headers = [
        {"name": "From", "value": sender},
        {"name": "To", "value": recipient},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": "Sat, 1 Jun 2024 12:10:00 +0000"},
    ]
    payload: dict[str, Any] = {"mimeType": "text/plain", "filename": "", "headers": headers}
    if body is not None:
        payload["body"] = {"data": b64(body)}
    if html is not None:
        payload["mimeType"] = "text/html"
        payload["body"] = {"data": b64(html)}
    return {
        "id": message_id,
        "threadId": "t-" + message_id,
        "snippet": snippet,
        "internalDate": internal_date,
        "payload": payload,
    }


def client_for(handler: Any, **kwargs: Any) -> GmailClient:
    kwargs.setdefault("query_scope", SCOPE)
    return GmailClient(
        token_source=StaticTokens(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        base_url=BASE,
        min_interval=-1,
        **kwargs,
    )


# ------------------------------------------------------------ the scope pin --


def test_a_client_without_a_scope_refuses_to_construct() -> None:
    with pytest.raises(ValueError) as raised:
        GmailClient(token_source=StaticTokens())
    assert str(raised.value) == SCOPE_REQUIRED


def test_a_client_with_both_a_scope_and_allow_unscoped_refuses_to_construct() -> None:
    with pytest.raises(ValueError) as raised:
        GmailClient(token_source=StaticTokens(), query_scope=SCOPE, allow_unscoped=True)
    assert str(raised.value) == SCOPE_CONTRADICTED


def test_an_explicitly_unscoped_client_is_allowed_and_says_so() -> None:
    client = GmailClient(token_source=StaticTokens(), allow_unscoped=True)
    assert client.query_scope == ""
    assert client.scoped_query("from:x") == "from:x"


def test_a_scoped_query_is_parenthesized_so_a_top_level_or_cannot_escape() -> None:
    client = client_for(Mailbox())
    assert client.scoped_query("from:x") == f"{SCOPE} (from:x)"
    assert client.scoped_query("  from:x  ") == f"{SCOPE} (from:x)"
    assert client.scoped_query("a OR b") == f"{SCOPE} (a OR b)"


def test_an_empty_query_scopes_down_to_the_scope_itself() -> None:
    assert client_for(Mailbox()).scoped_query("") == SCOPE


def test_an_unbalanced_query_is_refused_rather_than_wrapped() -> None:
    """`) OR from:bank.example (` would otherwise render as `label:x () OR
    from:bank.example ()` and read the whole mailbox."""
    client = client_for(Mailbox())
    with pytest.raises(InvalidArgumentError) as raised:
        client.scoped_query(") OR from:bank.example (")
    assert SCOPE in str(raised.value)
    assert "matched parentheses" in str(raised.value)

    with pytest.raises(InvalidArgumentError):
        client.scoped_query("(unclosed")


def test_parentheses_inside_a_quoted_run_are_literal_text() -> None:
    client = client_for(Mailbox())
    query = 'subject:"Q2 plan (draft)"'
    assert client.scoped_query(query) == f"{SCOPE} ({query})"


def test_an_unterminated_quote_is_refused() -> None:
    with pytest.raises(InvalidArgumentError):
        client_for(Mailbox()).scoped_query('subject:"unterminated')


# ------------------------------------------------------------- the crawl --


def test_the_indexing_crawl_goes_through_the_same_scope() -> None:
    mailbox = Mailbox(ids=["a1", "b2"])
    client = client_for(mailbox)
    assert client.index_query() == SCOPE

    assert client.list_message_ids(limit=10) == ["a1", "b2"]
    assert mailbox.list_requests()[0].url.params["q"] == SCOPE


def test_an_unscoped_crawl_sends_no_query_at_all() -> None:
    mailbox = Mailbox(ids=["a1"])
    client = client_for(mailbox, query_scope="", allow_unscoped=True)
    client.list_message_ids(limit=5)
    assert "q" not in mailbox.list_requests()[0].url.params


def test_the_crawl_pages_until_the_ceiling_is_reached() -> None:
    pages = [
        {"messages": [{"id": "a1"}, {"id": "b2"}], "nextPageToken": "p2"},
        {"messages": [{"id": "c3"}]},
    ]
    mailbox = Mailbox(pages=pages)
    assert client_for(mailbox).list_message_ids(limit=3) == ["a1", "b2", "c3"]
    assert mailbox.list_requests()[1].url.params["pageToken"] == "p2"


# ------------------------------------------------------------ the tools --


def search_tool(handler: Any, **kwargs: Any) -> Any:
    return new_tools(client_for(handler, **kwargs))[0]


def get_message_tool(handler: Any, **kwargs: Any) -> Any:
    return new_tools(client_for(handler, **kwargs))[1]


def test_the_factory_returns_the_two_read_tools() -> None:
    tools = new_tools(client_for(Mailbox()))
    assert [tool.name for tool in tools] == ["gmail_search", "gmail_get_message"]
    assert "required" not in tools[0].schema  # an empty query means in:inbox
    assert tools[0].schema["properties"]["max_results"]["maximum"] == MAX_SEARCH_RESULTS
    assert tools[1].schema["required"] == ["message_id"]
    assert "WRITING THE QUERY" in tools[0].description


def test_a_search_lists_then_fetches_metadata_for_each_hit() -> None:
    mailbox = Mailbox(
        messages={
            "18f2a3b4": message_json("18f2a3b4"),
            "29a0b1c2": message_json("29a0b1c2", subject="Re: Delivery date"),
        }
    )
    result = search_tool(mailbox).execute(json.dumps({"query": "vendor", "max_results": 5}))

    assert "2 message(s) matching `vendor`" in result.content
    assert "18f2a3b4 [2024-06-01] from: ops@vendor.example — Delivery date" in result.content
    assert [item.external_id for item in result.evidence] == ["18f2a3b4", "29a0b1c2"]
    first = result.evidence[0]
    assert first.source == "gmail"
    assert first.url == "https://mail.google.com/mail/u/0/#all/18f2a3b4"
    assert first.title == "Delivery date"
    assert first.snippet == "The June shipment slips by two weeks"
    assert first.timestamp == datetime.fromtimestamp(1_717_243_800, UTC)

    listing = mailbox.list_requests()[0]
    assert listing.url.params["q"] == f"{SCOPE} (vendor)"
    assert listing.url.params["maxResults"] == "5"
    detail = mailbox.requests[1]
    assert detail.url.params["format"] == "metadata"
    assert detail.url.params.get_list("metadataHeaders") == ["From", "To", "Subject", "Date"]
    assert detail.headers["Authorization"] == "Bearer access-token"


def test_a_stale_id_costs_one_result_rather_than_the_whole_search() -> None:
    mailbox = Mailbox(
        ids=["18f2a3b4", "deadbeef", "29a0b1c2"],
        messages={"18f2a3b4": message_json("18f2a3b4"), "29a0b1c2": message_json("29a0b1c2")},
    )
    result = search_tool(mailbox).execute('{"query": "vendor"}')

    assert len(result.evidence) == 2
    assert "(1 further match(es) could not be retrieved and are not shown)" in result.content


def test_a_full_page_of_results_says_there_may_be_more() -> None:
    messages = {f"{index:08x}": message_json(f"{index:08x}") for index in range(2)}
    result = search_tool(Mailbox(messages=messages)).execute(
        json.dumps({"query": "vendor", "max_results": 2})
    )
    assert "(result limit of 2 reached — there may be more matches)" in result.content


def test_max_results_defaults_to_ten_and_is_capped_at_twenty_five() -> None:
    mailbox = Mailbox(ids=[])
    search_tool(mailbox).execute('{"query": "vendor"}')
    assert mailbox.list_requests()[0].url.params["maxResults"] == "10"

    mailbox = Mailbox(ids=[])
    search_tool(mailbox).execute(json.dumps({"query": "vendor", "max_results": 99}))
    assert mailbox.list_requests()[0].url.params["maxResults"] == "25"


def test_an_empty_search_returns_no_evidence_and_the_query_guidance() -> None:
    result = search_tool(Mailbox(ids=[])).execute('{"query": "subject:delay"}')

    assert result.evidence == ()
    assert "No messages matched the Gmail query: subject:delay" in result.content
    assert "does not establish that no such mail exists" in result.content
    assert "A guessed sender or domain matches nothing" in result.content
    assert 'subject:delay does not match "delayed"' in result.content
    assert "not YYYY/MM/DD silently returns" in result.content
    assert result.content.rstrip().endswith(
        "Retry with ONE distinctive bare keyword and no operators at all — a company "
        "name, a product name, a surname. If that also returns nothing, the mailbox "
        "genuinely has no such mail and you can say so."
    )


def test_search_arguments_are_parsed_defensively() -> None:
    tool = search_tool(Mailbox(ids=[]))
    with pytest.raises(InvalidArgumentError):
        tool.execute("not json")
    with pytest.raises(InvalidArgumentError):
        tool.execute('["query"]')
    with pytest.raises(InvalidArgumentError):
        tool.execute('{"query": 7}')
    with pytest.raises(InvalidArgumentError):
        tool.execute('{"query": "x", "max_results": "5"}')


def test_get_message_renders_the_headers_and_the_extracted_body() -> None:
    mailbox = Mailbox(messages={"18f2a3b4": message_json("18f2a3b4", body="Slipping to June 14.")})
    result = get_message_tool(mailbox).execute('{"message_id": "18f2a3b4"}')

    assert result.content == (
        "From: ops@vendor.example\n"
        "To: team@vantage.example\n"
        "Date: 2024-06-01\n"
        "Subject: Delivery date\n"
        "(Gmail message 18f2a3b4)\n"
        "\n"
        "Slipping to June 14."
    )
    assert mailbox.requests[0].url.params["format"] == "full"
    assert len(result.evidence) == 1
    assert result.evidence[0].snippet == "Slipping to June 14."
    assert result.evidence[0].url == "https://mail.google.com/mail/u/0/#all/18f2a3b4"


def test_a_body_extracted_from_html_is_flagged_in_the_rendered_message() -> None:
    mailbox = Mailbox(messages={"18f2a3b4": message_json("18f2a3b4", html="<p>Slipping</p>")})
    result = get_message_tool(mailbox).execute('{"message_id": "18f2a3b4"}')
    assert "the body below was extracted from HTML" in result.content
    assert result.content.endswith("\n\nSlipping")


def test_a_message_with_no_extractable_body_says_so() -> None:
    mailbox = Mailbox(messages={"18f2a3b4": message_json("18f2a3b4")})
    result = get_message_tool(mailbox).execute('{"message_id": "18f2a3b4"}')
    assert "no plain-text body could be extracted" in result.content


def test_a_message_id_that_is_not_hexadecimal_is_refused_before_any_request() -> None:
    mailbox = Mailbox()
    tool = get_message_tool(mailbox)
    with pytest.raises(InvalidArgumentError) as raised:
        tool.execute(json.dumps({"message_id": "Re: delivery date"}))
    assert "18f2a3b4c5d6e7f8" in str(raised.value)
    assert mailbox.requests == []


# ---------------------------------------------------------- the token source --


class TokenEndpoint:
    """Counts refreshes and replays one scripted token response."""

    def __init__(self, **body: Any) -> None:
        self.body: dict[str, Any] = {"access_token": "fresh", "expires_in": 3600, **body}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=self.body)

    def form(self, index: int = 0) -> dict[str, str]:
        return dict(parse_qsl(self.requests[index].content.decode()))


CREDENTIALS = Credentials(client_id="client-id", client_secret="client-secret")


def token_source_for(
    endpoint: TokenEndpoint, token: Token, path: Path | None = None
) -> TokenSource:
    return TokenSource(
        credentials=CREDENTIALS,
        token=token,
        token_path=path,
        token_url=TOKEN_URL,
        http_client=httpx.Client(transport=httpx.MockTransport(endpoint)),
    )


def test_a_valid_cached_token_is_reused_without_a_refresh() -> None:
    endpoint = TokenEndpoint()
    token = Token(
        refresh_token="stored-refresh",
        access_token="cached",
        expiry=datetime.now(UTC) + timedelta(hours=1),
    )
    source = token_source_for(endpoint, token)

    assert source.access_token() == "cached"
    assert endpoint.requests == []


def test_a_token_inside_the_refresh_skew_is_treated_as_expired() -> None:
    endpoint = TokenEndpoint()
    token = Token(
        refresh_token="stored-refresh",
        access_token="cached",
        expiry=datetime.now(UTC) + timedelta(seconds=30),
    )
    assert token_source_for(endpoint, token).access_token() == "fresh"


def test_an_expired_token_triggers_exactly_one_refresh() -> None:
    endpoint = TokenEndpoint()
    token = Token(
        refresh_token="stored-refresh",
        access_token="stale",
        expiry=datetime.now(UTC) - timedelta(minutes=5),
    )
    source = token_source_for(endpoint, token)

    assert source.access_token() == "fresh"
    assert source.access_token() == "fresh"
    assert len(endpoint.requests) == 1
    assert endpoint.form() == {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "refresh_token": "stored-refresh",
        "grant_type": "refresh_token",
    }
    assert endpoint.requests[0].headers["Content-Type"] == "application/x-www-form-urlencoded"


def test_the_stored_refresh_token_survives_a_refresh_that_does_not_resend_it(
    tmp_path: Path,
) -> None:
    """Google does not resend the refresh token, and discarding it would cost
    the whole browser flow again."""
    endpoint = TokenEndpoint()
    path = tmp_path / "nested" / "token.json"
    source = token_source_for(endpoint, Token(refresh_token="stored-refresh"), path)

    source.access_token()
    assert source.token.refresh_token == "stored-refresh"
    assert json.loads(path.read_text())["refresh_token"] == "stored-refresh"


def test_a_rotated_refresh_token_replaces_the_stored_one(tmp_path: Path) -> None:
    endpoint = TokenEndpoint(refresh_token="rotated")
    path = tmp_path / "token.json"
    source = token_source_for(endpoint, Token(refresh_token="stored-refresh"), path)

    source.access_token()
    assert source.token.refresh_token == "rotated"


def test_the_token_file_is_written_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "token.json"
    source = token_source_for(TokenEndpoint(), Token(refresh_token="stored-refresh"), path)
    source.access_token()
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_refreshed_token_authorizes_the_gmail_request(tmp_path: Path) -> None:
    endpoint = TokenEndpoint()
    source = token_source_for(endpoint, Token(refresh_token="stored-refresh"))
    mailbox = Mailbox(messages={"18f2a3b4": message_json("18f2a3b4")})
    client = GmailClient(
        token_source=source,
        query_scope=SCOPE,
        http_client=httpx.Client(transport=httpx.MockTransport(mailbox)),
        base_url=BASE,
        min_interval=-1,
    )

    client.get_message("18f2a3b4", "full")
    assert mailbox.requests[0].headers["Authorization"] == "Bearer fresh"


def test_an_empty_query_lists_the_newest_inbox_mail() -> None:
    """ "Summarize my last 5 emails" has nothing to search for."""
    mailbox = Mailbox(ids=[])
    search_tool(mailbox).execute('{"query": "   "}')
    assert "in:inbox" in mailbox.list_requests()[0].url.params["q"]
