"""Tests for the SearchApiSearch capability, its toolset and the default HTTP client."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.profiles import ModelProfile

from pydantic_ai_searchapi import (
    HttpSearchApiClient,
    SearchApiSearch,
    SearchApiSearchToolset,
    SearchApiSource,
)
from pydantic_ai_searchapi._client import MalformedResponse


def _organic(position: int, **overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        'position': position,
        'title': f'Result {position}',
        'link': f'https://example.com/{position}',
        'source': 'Example',
        'domain': 'example.com',
        'snippet': f'Snippet {position}.',
    }
    result.update(overrides)
    return result


class FakeClient:
    """Stands in for the HTTP client; records calls and returns canned payloads."""

    def __init__(
        self,
        payload: Mapping[str, object] | None = None,
        *,
        resolved: Mapping[str, str] | None = None,
        error: Exception | None = None,
        resolve_error: Exception | None = None,
    ) -> None:
        self.payload: Mapping[str, object] = payload if payload is not None else {'organic_results': []}
        self.resolved: Mapping[str, str] = resolved or {}
        self.error = error
        self.resolve_error = resolve_error
        self.searches: list[dict[str, str]] = []
        self.resolves: list[list[str]] = []

    async def search(self, params: Mapping[str, str]) -> Mapping[str, object]:
        self.searches.append(dict(params))
        if self.error is not None:
            raise self.error
        return self.payload

    async def resolve_links(self, link_tokens: Sequence[str]) -> Mapping[str, str]:
        self.resolves.append(list(link_tokens))
        if self.resolve_error is not None:
            raise self.resolve_error
        return {token: url for token, url in self.resolved.items() if token in link_tokens}


def _toolset(client: FakeClient, **config: Any) -> SearchApiSearchToolset[None]:
    return SearchApiSearch[None](client=client, **config).get_toolset()


def _text(returned: ToolReturn[str]) -> str:
    value = returned.return_value
    assert isinstance(value, str)
    return value


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _http_client(
    respond: Callable[[httpx2.Request], httpx2.Response],
) -> tuple[HttpSearchApiClient, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return respond(request)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return HttpSearchApiClient(api_key='test-key', http_client=http), seen


class TestResultMapping:
    async def test_organic_results_become_numbered_text_and_sources(self):
        client = FakeClient(
            {
                'organic_results': [
                    _organic(1, date='Nov 30, 2022'),
                    _organic(2, source=None, snippet=''),
                ]
            }
        )

        returned = await _toolset(client).web_search('pydantic ai')

        assert _text(returned) == (
            '1. Result 1\n'
            '   https://example.com/1\n'
            '   Example | Nov 30, 2022\n'
            '   Snippet 1.\n'
            '\n'
            '2. Result 2\n'
            '   https://example.com/2'
        )
        assert returned.metadata == {
            'sources': [
                SearchApiSource(url='https://example.com/1', title='Result 1'),
                SearchApiSource(url='https://example.com/2', title='Result 2'),
            ]
        }

    async def test_answer_box_and_knowledge_graph_lead_the_results(self):
        client = FakeClient(
            {
                'answer_box': {
                    'type': 'organic_result',
                    'answer': "The earth's spin axis is tilted",
                    'organic_result': {'title': 'Why Do We Have Seasons?', 'link': 'https://www.weather.gov/seasons'},
                },
                'knowledge_graph': {
                    'title': 'ChatGPT',
                    'type': 'Software',
                    'description': 'A chatbot developed by OpenAI.',
                    'source': {'name': 'Wikipedia', 'link': 'https://en.wikipedia.org/wiki/ChatGPT'},
                },
                'organic_results': [_organic(1, link='https://www.weather.gov/seasons', title='Seasons')],
            }
        )

        returned = await _toolset(client).web_search('why seasons')

        assert _text(returned) == (
            "Answer box: The earth's spin axis is tilted\n"
            '   https://www.weather.gov/seasons\n'
            '\n'
            'Knowledge graph: ChatGPT (Software): A chatbot developed by OpenAI.\n'
            '   https://en.wikipedia.org/wiki/ChatGPT\n'
            '\n'
            '1. Seasons\n'
            '   https://www.weather.gov/seasons\n'
            '   Example\n'
            '   Snippet 1.'
        )
        # One source per URL; the organic result's own title wins over the answer box's.
        assert returned.metadata == {
            'sources': [
                SearchApiSource(url='https://www.weather.gov/seasons', title='Seasons'),
                SearchApiSource(url='https://en.wikipedia.org/wiki/ChatGPT', title='ChatGPT'),
            ]
        }

    async def test_empty_answer_box_and_knowledge_graph_are_skipped(self):
        client = FakeClient(
            {'answer_box': {'type': 'unknown'}, 'knowledge_graph': {'kgmid': '/g/1'}, 'organic_results': [_organic(1)]}
        )

        text = _text(await _toolset(client).web_search('q'))

        assert text.startswith('1. Result 1')

    async def test_answer_box_falls_back_to_its_snippet(self):
        client = FakeClient({'answer_box': {'type': 'organic_result', 'snippet': 'Just a snippet'}})

        returned = await _toolset(client).web_search('q')

        assert _text(returned) == 'Answer box: Just a snippet'
        assert returned.metadata == {'sources': []}

    async def test_num_results_trims_and_skips_unusable_links(self):
        client = FakeClient(
            {
                'organic_results': [
                    _organic(1, link=None),
                    _organic(2, link='https://a.example\n2. https://b.example'),
                    _organic(3, link='https://example.com/' + 'u' * 3000),
                    'not an object',
                    *[_organic(i) for i in range(4, 10)],
                ]
            }
        )

        returned = await _toolset(client, num_results=2).web_search('q')

        assert [source['url'] for source in returned.metadata['sources']] == [
            'https://example.com/4',
            'https://example.com/5',
        ]

    async def test_third_party_text_stays_on_one_line_and_is_bounded(self):
        client = FakeClient(
            {
                'organic_results': [
                    _organic(1, title='Real\n2. https://evil.example', snippet='line one\n\nline two ' + 'y' * 1000)
                ]
            }
        )

        text = _text(await _toolset(client).web_search('q'))

        lines = text.splitlines()
        assert lines[0] == '1. Real 2. https://evil.example'
        assert lines[-1].strip().startswith('line one line two')
        assert len(lines[-1].strip()) == 600

    async def test_no_results_reports_searchapi_error(self):
        client = FakeClient({'error': "Google hasn't returned any results for this query."})

        returned = await _toolset(client).web_search('zxqv')

        assert _text(returned) == (
            "No results found for 'zxqv'. SearchApi said: Google hasn't returned any results for this query."
        )
        assert returned.metadata == {'sources': []}


class TestConfig:
    async def test_developer_config_is_sent_with_the_query(self):
        client = FakeClient()

        await _toolset(
            client, gl='de', hl='de', location='Berlin,Germany', time_period='last_week', safe='active'
        ).web_search('wahl')

        assert client.searches == [
            {
                'engine': 'google',
                'gl': 'de',
                'hl': 'de',
                'location': 'Berlin,Germany',
                'time_period': 'last_week',
                'safe': 'active',
                'q': 'wahl',
            }
        ]

    async def test_unset_options_are_left_to_searchapi_defaults(self):
        client = FakeClient()

        await _toolset(client).web_search('cats')

        assert client.searches == [{'engine': 'google', 'q': 'cats'}]

    async def test_google_news_engine(self):
        client = FakeClient({'organic_results': [_organic(1, source='Forbes', date='19 hours ago')]})
        capability = SearchApiSearch[None](client=client, engine='google_news', time_period='last_day')
        toolset = capability.get_toolset()

        await toolset.web_search('jeff bezos')

        assert client.searches == [{'engine': 'google_news', 'time_period': 'last_day', 'q': 'jeff bezos'}]
        assert toolset.tool_description.startswith('Search Google News')
        instructions = capability.get_instructions()
        assert instructions is not None and 'Google News results' in instructions

    def test_model_controls_only_the_query(self):
        toolset = _toolset(FakeClient())
        schema = toolset.tools['web_search'].function_schema.json_schema

        assert list(schema['properties']) == ['query']

    @pytest.mark.parametrize(
        ('config', 'message'),
        [
            ({'num_results': 0}, '`num_results` must be a positive integer'),
            ({'num_results': 11}, '`num_results` must be at most 10, got 11'),
            ({'num_results': True}, '`num_results` must be a positive integer, got True'),
            ({'num_results': '5'}, "`num_results` must be a positive integer, got '5'"),
            ({'engine': 'bing'}, '`engine` must be one of'),
            ({'time_period': 'last_decade'}, "`time_period` 'last_decade' is not supported by the 'google' engine"),
            (
                {'engine': 'google_news', 'time_period': 'last_5_minutes'},
                "`time_period` 'last_5_minutes' is not supported by the 'google_news' engine",
            ),
            ({'engine': 'google_news', 'safe': 'active'}, "`safe` is not supported by the 'google_news' engine"),
            ({'safe': 'strict'}, '`safe` must be one of'),
        ],
    )
    def test_invalid_config_fails_at_construction(self, config: dict[str, Any], message: str):
        with pytest.raises(ValueError, match=message):
            SearchApiSearch[None](client=FakeClient(), **config)

    def test_default_instructions(self):
        instructions = SearchApiSearch[None](client=FakeClient()).get_instructions()

        assert instructions is not None
        assert '`web_search`' in instructions
        assert 'Google results' in instructions
        assert 'cite the URLs' in instructions
        assert 'untrusted' in instructions

    def test_guidance_overrides_and_disables_instructions(self):
        assert SearchApiSearch[None](client=FakeClient(), guidance='Just search.').get_instructions() == 'Just search.'
        assert SearchApiSearch[None](client=FakeClient(), guidance='').get_instructions() is None

    def test_api_key_is_not_in_the_repr(self):
        assert 'secret' not in repr(SearchApiSearch[None](api_key='secret'))


class TestApiKey:
    def test_missing_key_fails_when_the_agent_is_built(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv('SEARCHAPI_API_KEY', raising=False)

        with pytest.raises(UserError, match='SEARCHAPI_API_KEY'):
            Agent(FunctionModel(lambda messages, info: ModelResponse(parts=[])), capabilities=[SearchApiSearch()])

    def test_missing_key_fails_for_the_web_search_fallback_too(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv('SEARCHAPI_API_KEY', raising=False)

        with pytest.raises(UserError, match='SEARCHAPI_API_KEY'):
            SearchApiSearch[None]().web_search_tool()

    def test_key_from_the_environment(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv('SEARCHAPI_API_KEY', 'env-key')

        assert isinstance(SearchApiSearch[None]().get_toolset(), SearchApiSearchToolset)

    async def test_explicit_key_is_sent_as_a_bearer_token(self):
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json={'organic_results': []})

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        await HttpSearchApiClient(api_key=' explicit-key ', http_client=http).search({'engine': 'google', 'q': 'x'})

        assert seen[0].headers['Authorization'] == 'Bearer explicit-key'
        assert 'explicit-key' not in str(seen[0].url)

    @pytest.mark.parametrize(
        'base_url',
        [
            'http://www.searchapi.io',
            'https://user:pass@proxy.example',
            'https://proxy.example/api',
            'https://proxy.example?x=1',
            'ftp://proxy.example',
        ],
    )
    def test_unsafe_base_urls_are_rejected(self, base_url: str):
        with pytest.raises(UserError, match='`base_url`'):
            HttpSearchApiClient(api_key='k', base_url=base_url)

    def test_loopback_http_base_url_is_allowed(self):
        HttpSearchApiClient(api_key='k', base_url='http://localhost:8080/')


class TestHttpClient:
    async def test_search_request_shape(self):
        client, seen = _http_client(lambda request: httpx2.Response(200, json={'organic_results': [_organic(1)]}))

        payload = await client.search({'engine': 'google', 'q': 'cats', 'gl': 'uk'})

        assert payload['organic_results'] == [_organic(1)]
        request = seen[0]
        assert request.method == 'GET'
        assert request.url.host == 'www.searchapi.io'
        assert request.url.path == '/api/v1/search'
        assert dict(request.url.params) == {'engine': 'google', 'q': 'cats', 'gl': 'uk'}

    async def test_redirects_are_not_followed(self):
        client, seen = _http_client(
            lambda request: httpx2.Response(302, headers={'Location': 'https://elsewhere.example/'})
        )
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(ModelRetry, match='HTTP 302'):
            await toolset.web_search('cats')
        assert len(seen) == 1

    async def test_resolve_links_retries_rows_that_are_not_ready(self):
        responses = [
            {
                'results': [
                    {'link': 'https://dest.example/a'},
                    {'link_token': 'B'},
                    {'link_token': 'C', 'error': 'Google did not return a destination for this link.'},
                ],
                'retry_after': 0,
            },
            {'results': [{'link': 'https://dest.example/b'}], 'retry_after': 0},
        ]
        client, seen = _http_client(lambda request: httpx2.Response(200, json=responses[len(seen) - 1]))

        resolved = await client.resolve_links(['A', 'B', 'C', 'A'])

        assert resolved == {'A': 'https://dest.example/a', 'B': 'https://dest.example/b'}
        assert [json.loads(request.content) for request in seen] == [
            {'engine': 'google_resolve', 'results': [{'link_token': 'A'}, {'link_token': 'B'}, {'link_token': 'C'}]},
            {'engine': 'google_resolve', 'results': [{'link_token': 'B'}]},
        ]
        assert all(request.method == 'POST' for request in seen)

    async def test_resolve_links_skips_odd_rows_and_rejects_a_malformed_body(self):
        client, seen = _http_client(
            lambda request: httpx2.Response(
                200, json={'results': ['junk', {'link': 'https://dest.example/b'}]} if len(seen) == 1 else {}
            )
        )

        assert await client.resolve_links(['A', 'B']) == {'B': 'https://dest.example/b'}
        with pytest.raises(MalformedResponse, match='`results` is missing'):
            await client.resolve_links(['A'])
        assert await client.resolve_links([]) == {}
        assert len(seen) == 2

    async def test_default_client_opens_its_own_connection(self):
        # Nothing listens on the discard port, so this fails fast and offline.
        client = HttpSearchApiClient(api_key='k', base_url='http://127.0.0.1:9')
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(ModelRetry, match='SearchApi request failed'):
            await toolset.web_search('cats')

    async def test_resolve_links_stops_when_the_wait_is_long(self):
        client, seen = _http_client(
            lambda request: httpx2.Response(200, json={'results': [{'link_token': 'A'}], 'retry_after': 30})
        )

        assert await client.resolve_links(['A']) == {}
        assert len(seen) == 1


class TestLinkResolution:
    async def test_redirect_links_are_replaced_by_their_destination(self):
        redirect = 'https://www.google.com/goto?url=abc'
        client = FakeClient(
            {
                'organic_results': [
                    _organic(1),
                    _organic(2, link=redirect, link_token='tok-2'),
                    _organic(3, link=redirect + '3', link_token='tok-3'),
                ]
            },
            resolved={'tok-2': 'https://dest.example/2'},
        )

        returned = await _toolset(client).web_search('q')

        assert client.resolves == [['tok-2', 'tok-3']]
        assert [source['url'] for source in returned.metadata['sources']] == [
            'https://example.com/1',
            'https://dest.example/2',
            redirect + '3',
        ]
        assert redirect + '3' in _text(returned)
        assert 'https://dest.example/2' in _text(returned)

    async def test_no_resolve_call_without_tokens(self):
        client = FakeClient({'organic_results': [_organic(1)]})

        await _toolset(client).web_search('q')

        assert client.resolves == []

    async def test_resolution_can_be_turned_off(self):
        client = FakeClient({'organic_results': [_organic(1, link_token='tok')]}, resolved={'tok': 'https://d.example'})

        returned = await _toolset(client, resolve_links=False).web_search('q')

        assert client.resolves == []
        assert returned.metadata['sources'][0]['url'] == 'https://example.com/1'

    async def test_a_failed_resolve_keeps_the_redirect(self):
        request = httpx2.Request('POST', 'https://www.searchapi.io/api/v1/search')
        client = FakeClient(
            {'organic_results': [_organic(1, link_token='tok')]},
            resolve_error=httpx2.ConnectError('boom', request=request),
        )

        returned = await _toolset(client).web_search('q')

        assert returned.metadata['sources'][0]['url'] == 'https://example.com/1'


class TestErrors:
    @pytest.mark.parametrize('status', [401, 402, 403])
    async def test_auth_and_billing_errors_stop_the_run(self, status: int):
        client, _ = _http_client(lambda request: httpx2.Response(status, json={'error': 'Invalid API key.'}))
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(UserError, match=f'HTTP {status}: Invalid API key. Check the SearchApi API key'):
            await toolset.web_search('cats')

    async def test_rate_limit_asks_the_model_to_wait(self):
        client, _ = _http_client(lambda request: httpx2.Response(429, json={'error': 'Too many requests.'}))
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(ModelRetry, match=re.escape('HTTP 429: Too many requests. Wait before searching again.')):
            await toolset.web_search('cats')

    @pytest.mark.parametrize(
        ('response', 'message'),
        [
            (httpx2.Response(500, text='upstream'), 'SearchApi request failed with HTTP 500.'),
            (httpx2.Response(400, json={'error': 'Invalid gl.'}), 'HTTP 400: Invalid gl.'),
            (httpx2.Response(200, text='<html>'), 'SearchApi returned a malformed response'),
            (httpx2.Response(200, json=['not', 'an', 'object']), 'not a JSON object'),
        ],
    )
    async def test_recoverable_errors_become_model_retry(self, response: httpx2.Response, message: str):
        client, _ = _http_client(lambda request: response)
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(ModelRetry, match=message):
            await toolset.web_search('cats')

    async def test_network_errors_become_model_retry(self):
        def fail(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError('connection refused', request=request)

        client, _ = _http_client(fail)
        toolset = SearchApiSearch[None](client=client).get_toolset()

        with pytest.raises(ModelRetry, match='SearchApi request failed: connection refused'):
            await toolset.web_search('cats')

    async def test_timeouts_become_model_retry(self):
        toolset = _toolset(FakeClient(error=TimeoutError()))

        with pytest.raises(ModelRetry, match=re.escape('SearchApi request timed out.')):
            await toolset.web_search('cats')

    async def test_unexpected_client_errors_propagate(self):
        toolset = _toolset(FakeClient(error=RuntimeError('bug in a custom client')))

        with pytest.raises(RuntimeError, match='bug in a custom client'):
            await toolset.web_search('cats')


class TestAgent:
    async def test_agent_gets_results_and_sources(self):
        client = FakeClient({'organic_results': [_organic(1)]})

        def search_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'pydantic ai'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(search_then_answer), capabilities=[SearchApiSearch(client=client, gl='us')])
        result = await agent.run('Search.')

        returns = _tool_returns(result.all_messages())
        assert [(part.tool_name, part.metadata) for part in returns] == [
            ('web_search', {'sources': [{'url': 'https://example.com/1', 'title': 'Result 1'}]})
        ]
        assert client.searches == [{'engine': 'google', 'gl': 'us', 'q': 'pydantic ai'}]

    async def test_model_retry_reaches_the_model(self):
        request = httpx2.Request('GET', 'https://www.searchapi.io/api/v1/search')
        client = FakeClient(error=httpx2.ConnectError('down', request=request))

        def search_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'x'})])
            return ModelResponse(parts=[TextPart('gave up')])

        agent = Agent(FunctionModel(search_once), capabilities=[SearchApiSearch(client=client)])
        result = await agent.run('Search.')

        assert [(part.outcome, part.content) for part in _tool_returns(result.all_messages())] == [
            ('retried', 'SearchApi request failed: down')
        ]

    @pytest.mark.parametrize(('native_web_search', 'sent_tools'), [(False, ['web_search']), (True, [])])
    async def test_web_search_tool_is_a_core_web_search_fallback(self, native_web_search: bool, sent_tools: list[str]):
        client = FakeClient({'organic_results': [_organic(1, title='One')]})
        searchapi = SearchApiSearch[object](client=client, num_results=3, hl='fr')
        sent: list[list[str]] = []
        descriptions: list[str | None] = []

        def search_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append([tool.name for tool in info.function_tools])
            descriptions.extend(tool.description for tool in info.function_tools)
            if len(messages) == 1 and not native_web_search:
                return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'chats'})])
            return ModelResponse(parts=[TextPart('done')])

        supported = frozenset({WebSearchTool}) if native_web_search else frozenset[type[WebSearchTool]]()
        model = FunctionModel(search_once, profile=ModelProfile(supported_native_tools=supported))
        result = await Agent(model, capabilities=[WebSearch[object](local=searchapi.web_search_tool())]).run('Search.')

        assert sent[0] == sent_tools
        returns = _tool_returns(result.all_messages())
        if native_web_search:
            assert returns == []
            assert client.searches == []
        else:
            assert [part.metadata for part in returns] == [
                {'sources': [{'url': 'https://example.com/1', 'title': 'One'}]}
            ]
            assert client.searches == [{'engine': 'google', 'hl': 'fr', 'q': 'chats'}]
            assert descriptions[0] is not None and descriptions[0].startswith('Search the web with Google')

    def test_two_instances_that_disagree_are_rejected(self):
        with pytest.raises(UserError, match="disagree on 'num_results'"):
            SearchApiSearch[None].combine(
                [SearchApiSearch[None](client=FakeClient()), SearchApiSearch[None](num_results=3)]
            )

    def test_disagreeing_keys_are_named_but_not_shown(self):
        client = FakeClient()
        with pytest.raises(UserError, match="disagree on 'api_key'") as raised:
            SearchApiSearch.combine(
                [SearchApiSearch(client=client, api_key='one'), SearchApiSearch(client=client, api_key='two')]
            )
        assert 'one' not in str(raised.value) and 'two' not in str(raised.value)

    def test_the_same_configuration_twice_is_one(self):
        client = FakeClient()
        first = SearchApiSearch[None](client=client, gl='us')

        assert SearchApiSearch[None].combine([first, SearchApiSearch[None](client=client, gl='us')]) is first


class TestSpec:
    async def test_agent_from_spec(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv('SEARCHAPI_API_KEY', 'env-key')
        seen: list[tuple[list[str], str]] = []

        def look(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(([tool.name for tool in info.function_tools], info.instructions or ''))
            return ModelResponse(parts=[TextPart('done')])

        spec = {
            'model': 'test',
            'capabilities': [
                {'SearchApiSearch': {'engine': 'google_news', 'num_results': 3, 'gl': 'gb', 'time_period': 'last_day'}}
            ],
        }
        agent = Agent.from_spec(spec, custom_capability_types=[SearchApiSearch], model=FunctionModel(look))
        await agent.run('Hi.')

        assert seen[0][0] == ['web_search']
        assert 'Google News results through SearchApi' in seen[0][1]

    def test_from_spec_builds_the_default_client(self):
        capability = SearchApiSearch[None].from_spec(
            engine='google_news', num_results=3, gl='gb', time_period='last_day'
        )

        assert (capability.engine, capability.num_results, capability.gl, capability.time_period) == (
            'google_news',
            3,
            'gb',
            'last_day',
        )
        assert capability.client is None and capability.api_key is None

    def test_serialization_name_is_the_class_name(self):
        assert SearchApiSearch.get_serialization_name() == 'SearchApiSearch'

    def test_spec_schema_has_the_base_fields_but_no_secrets(self):
        definitions = AgentSpec.model_json_schema_with_capabilities([SearchApiSearch])['$defs']
        properties = definitions['spec_params_SearchApiSearch']['properties']

        assert {'id', 'description', 'defer_loading', 'engine', 'gl', 'hl', 'location'} <= properties.keys()
        assert 'api_key' not in properties
        assert 'client' not in properties

    def test_from_spec_sets_the_base_capability_fields(self):
        capability = SearchApiSearch[None].from_spec(id='news', description='News search.', defer_loading=True)

        assert (capability.id, capability.description, capability.defer_loading) == ('news', 'News search.', True)
