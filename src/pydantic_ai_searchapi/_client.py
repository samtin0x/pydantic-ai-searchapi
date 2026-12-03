"""The SearchApi client protocol and its default `httpx2` implementation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Protocol, cast

import anyio
import httpx2
from pydantic_ai.exceptions import UserError

API_KEY_ENV = 'SEARCHAPI_API_KEY'


def mapping(value: object) -> dict[str, object] | None:
    """Narrow a decoded JSON value to a string-keyed mapping, or `None` if it is not an object."""
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in cast(dict[object, object], value).items()}


def items(value: object) -> list[object]:
    """Narrow a decoded JSON value to a list, or an empty one if it is not an array."""
    return cast(list[object], value) if isinstance(value, list) else []


class MalformedResponse(Exception):
    """A 2xx response from SearchApi whose body is not the JSON object its API documents."""


class SearchApiClient(Protocol):
    """The subset of the SearchApi API that `SearchApiSearchToolset` calls.

    Any object with these two methods can back the toolset. Pass one via
    `SearchApiSearch.client` to configure authentication or the base URL
    explicitly, or to substitute a fake in tests.
    """

    async def search(self, params: Mapping[str, str]) -> Mapping[str, object]:
        """Run one search with these query parameters and return the decoded response object."""
        ...  # pragma: no cover

    async def resolve_links(self, link_tokens: Sequence[str]) -> Mapping[str, str]:
        """Resolve Google redirect links, returning `link_token -> destination URL` for those that resolved."""
        ...  # pragma: no cover


class HttpSearchApiClient:
    """The default `SearchApiClient`, talking to the SearchApi REST API over `httpx2`.

    Searches are `GET /api/v1/search` with the engine parameters in the query
    string. Google redirect links are resolved with the free `google_resolve`
    engine, a `POST` to the same path. The key is sent as a bearer token,
    never in the URL.
    """

    _DEFAULT_BASE_URL = 'https://www.searchapi.io'
    _PATH = '/api/v1/search'
    _TIMEOUT_SECONDS = 30.0
    _RESOLVE_ATTEMPTS = 3
    _MAX_RESOLVE_WAIT_SECONDS = 3.0

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Configure the client.

        Args:
            api_key: The SearchApi API key. Defaults to the `SEARCHAPI_API_KEY`
                environment variable.
            base_url: The API base URL, for a proxy. Defaults to
                `https://www.searchapi.io`. It must be `https`, or plain `http`
                against loopback, with no path, query, or credentials.
            http_client: The `httpx2.AsyncClient` to send every request through,
                to reuse connections or configure a proxy or TLS. It stays open;
                closing it is up to you. Defaults to a new client for each
                request.

        Raises:
            UserError: If no API key is given or set in the environment, or
                `base_url` is not an acceptable URL.
        """
        key = (api_key if api_key is not None else os.environ.get(API_KEY_ENV, '')).strip()
        if not key:
            raise UserError(
                f'SearchApi needs an API key: pass `api_key=` or set the `{API_KEY_ENV}` environment variable. '
                'Get one at https://www.searchapi.io.'
            )
        base = (base_url or self._DEFAULT_BASE_URL).rstrip('/')
        parsed = httpx2.URL(base)
        if parsed.userinfo:
            raise UserError('`base_url` must not contain credentials; pass the API key separately')
        loopback_http = parsed.scheme == 'http' and parsed.host in {'localhost', '127.0.0.1', '::1'}
        if (
            not parsed.host
            or parsed.path not in {'', '/'}
            or '?' in base
            or '#' in base
            or not (parsed.scheme == 'https' or loopback_http)
        ):
            raise UserError(
                '`base_url` must be an https:// URL, or http:// on loopback, with a host and no path, query or '
                f'fragment, got {base!r}'
            )
        self._api_key = key
        self._base_url = base
        self._http_client = http_client

    async def _request(
        self, method: str, *, params: Mapping[str, str] | None = None, payload: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Send one request and decode its JSON object body.

        The `httpx2` timeout bounds each read; the deadline bounds the whole
        exchange. Redirects are never followed, so the key stays with the
        configured host.
        """
        url = f'{self._base_url}{self._PATH}'
        headers = {'Authorization': f'Bearer {self._api_key}', 'Accept': 'application/json'}
        with anyio.fail_after(self._TIMEOUT_SECONDS):
            if self._http_client is not None:
                response = await self._http_client.request(
                    method, url, params=params, json=payload, headers=headers, follow_redirects=False
                )
            else:
                async with httpx2.AsyncClient(timeout=self._TIMEOUT_SECONDS) as client:
                    response = await client.request(
                        method, url, params=params, json=payload, headers=headers, follow_redirects=False
                    )
        response.raise_for_status()
        try:
            decoded: object = json.loads(response.content)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise MalformedResponse(str(error)) from error
        body = mapping(decoded)
        if body is None:
            raise MalformedResponse('the response body is not a JSON object')
        return body

    async def search(self, params: Mapping[str, str]) -> dict[str, object]:
        """Run one search via `GET /api/v1/search`."""
        return await self._request('GET', params=params)

    async def resolve_links(self, link_tokens: Sequence[str]) -> dict[str, str]:
        """Resolve redirect links via the `google_resolve` engine, which uses no search credits.

        A row that is not ready yet is sent again after the `retry_after` the
        API asks for, up to three attempts in all and only while the wait is
        short, so resolution never holds a search for long. Tokens that never
        resolve are left out of the result.
        """
        resolved: dict[str, str] = {}
        pending = list(dict.fromkeys(link_tokens))
        if not pending:
            return resolved
        for attempt in range(self._RESOLVE_ATTEMPTS):
            body = await self._request(
                'POST',
                payload={'engine': 'google_resolve', 'results': [{'link_token': token} for token in pending]},
            )
            if not isinstance(body.get('results'), list):
                raise MalformedResponse('`results` is missing or not a list')
            still_pending: list[str] = []
            for sent, raw in zip(pending, items(body.get('results')), strict=False):
                row = mapping(raw)
                if row is None:
                    continue
                link = row.get('link')
                if 'link_token' not in row:
                    if isinstance(link, str) and link:
                        resolved[sent] = link
                elif 'error' not in row:
                    still_pending.append(sent)
            pending = still_pending
            retry_after = body.get('retry_after', 0)
            if (
                not pending
                or attempt + 1 == self._RESOLVE_ATTEMPTS
                or not isinstance(retry_after, int | float)
                or retry_after > self._MAX_RESOLVE_WAIT_SECONDS
            ):
                break
            await anyio.sleep(max(float(retry_after), 0.0))
        return resolved
