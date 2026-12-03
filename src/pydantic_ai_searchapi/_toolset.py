"""SearchApi toolset: a `web_search` tool backed by the SearchApi Google engines."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Mapping
from typing import Concatenate, Literal, ParamSpec, TypedDict, TypeVar, get_args

import httpx2
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset

from pydantic_ai_searchapi._client import HttpSearchApiClient, MalformedResponse, SearchApiClient, items, mapping

SearchApiEngine = Literal['google', 'google_news']
"""The SearchApi engines `web_search` can run on."""

SearchApiTimePeriod = Literal[
    'last_1_minute',
    'last_5_minutes',
    'last_15_minutes',
    'last_30_minutes',
    'last_hour',
    'last_day',
    'last_week',
    'last_month',
    'last_year',
]
"""SearchApi's `time_period` values. `google_news` accepts `last_hour` and longer only."""

SearchApiSafe = Literal['active', 'blur', 'off']
"""SearchApi's `safe` values for the `google` engine: strict, blur explicit images (Google's default), or off."""

SEARCHAPI_MAX_RESULTS = 10
"""Results on one page of Google results; Google phased out `num`, so a page always holds ten."""

_TOOL_DESCRIPTIONS: dict[str, str] = {
    'google': 'Search the web with Google and return the top results, each with title, URL, and snippet.',
    'google_news': 'Search Google News and return the top articles, each with title, URL, source, date, and snippet.',
}

_NEWS_TIME_PERIODS = frozenset({'last_hour', 'last_day', 'last_week', 'last_month', 'last_year'})

_P = ParamSpec('_P')
_R = TypeVar('_R')
_SelfT = TypeVar('_SelfT')


class SearchApiSource(TypedDict):
    """One source behind a tool result, carried in `ToolReturn.metadata['sources']`."""

    url: str
    title: str | None


def validate_config(
    *,
    engine: object,
    num_results: object,
    time_period: object,
    safe: object,
) -> None:
    """Reject a configuration SearchApi would refuse, so it fails at construction and not mid-run."""
    if engine not in get_args(SearchApiEngine):
        raise ValueError(f'`engine` must be one of {get_args(SearchApiEngine)}, got {engine!r}')
    if isinstance(num_results, bool) or not isinstance(num_results, int) or num_results < 1:
        raise ValueError(f'`num_results` must be a positive integer, got {num_results!r}')
    if num_results > SEARCHAPI_MAX_RESULTS:
        raise ValueError(f'`num_results` must be at most {SEARCHAPI_MAX_RESULTS}, got {num_results!r}')
    if time_period is not None:
        allowed = _NEWS_TIME_PERIODS if engine == 'google_news' else frozenset(get_args(SearchApiTimePeriod))
        if time_period not in allowed:
            raise ValueError(f'`time_period` {time_period!r} is not supported by the {engine!r} engine')
    if safe is not None:
        if engine == 'google_news':
            raise ValueError("`safe` is not supported by the 'google_news' engine")
        if safe not in get_args(SearchApiSafe):
            raise ValueError(f'`safe` must be one of {get_args(SearchApiSafe)}, got {safe!r}')


class SearchApiSearchToolset(FunctionToolset[AgentDepsT]):
    """Gives an agent a `web_search` tool backed by SearchApi's Google engines.

    `web_search` returns up to `num_results` results, each with title, URL,
    source, date and snippet when SearchApi has them, led by Google's answer
    box and knowledge graph summary when the page has one.

    The tool returns a `ToolReturn` whose `return_value` is the text the model
    sees and whose `metadata['sources']` lists the URLs and titles behind it
    (`SearchApiSource` dicts), so applications can render citations from
    `ToolReturnPart.metadata` without parsing the text.
    """

    # Third-party page text, bounded so one result cannot fill the context. A
    # cut URL would name a different page, so an overlong one is dropped.
    _MAX_TITLE_CHARS = 300
    _MAX_SNIPPET_CHARS = 600
    _MAX_ANSWER_CHARS = 1000
    _MAX_URL_CHARS = 2048
    _MAX_ERROR_CHARS = 300

    def __init__(
        self,
        *,
        client: SearchApiClient | None = None,
        engine: SearchApiEngine = 'google',
        num_results: int = 5,
        gl: str | None = None,
        hl: str | None = None,
        location: str | None = None,
        time_period: SearchApiTimePeriod | None = None,
        safe: SearchApiSafe | None = None,
        resolve_links: bool = True,
        id: str | None = None,
    ) -> None:
        """Configure the tool.

        Args:
            client: The SearchApi client the tool calls. `None` builds an
                `HttpSearchApiClient` from the `SEARCHAPI_API_KEY` environment
                variable.
            engine: `'google'` for web results, `'google_news'` for news.
            num_results: How many results `web_search` returns, from 1 to 10.
            gl: Google country code, such as `'us'` or `'de'`.
            hl: Google interface language code, such as `'en'` or `'fr'`.
            location: Canonical location to search from, such as
                `'Austin,Texas,United States'`.
            time_period: Only return results from this recent period.
            safe: SafeSearch mode, `google` engine only.
            resolve_links: Resolve Google redirect links to their destination
                with SearchApi's free `google_resolve` engine.
            id: An optional unique ID for the toolset.

        Raises:
            ValueError: If the configuration is one SearchApi would refuse.
            UserError: If `client` is `None` and no API key is set.
        """
        super().__init__(id=id)
        validate_config(engine=engine, num_results=num_results, time_period=time_period, safe=safe)
        self._client: SearchApiClient = client if client is not None else HttpSearchApiClient()
        self._num_results = num_results
        self._resolve_links = resolve_links
        self._params: dict[str, str] = {'engine': engine}
        for name, value in (
            ('gl', gl),
            ('hl', hl),
            ('location', location),
            ('time_period', time_period),
            ('safe', safe),
        ):
            if value is not None:
                self._params[name] = value
        self.tool_description = _TOOL_DESCRIPTIONS[engine]
        """The `web_search` description the model sees, which names the configured engine."""
        self.add_function(self.web_search, name='web_search', description=self.tool_description)

    @staticmethod
    def _one_line(text: object, limit: int) -> str:
        """Collapse whitespace, so third-party text can't start a line that looks like another result."""
        return ' '.join(str(text).split())[:limit].rstrip()

    @classmethod
    def _usable_url(cls, value: object) -> str | None:
        url = value.strip() if isinstance(value, str) else ''
        if not url or len(url) > cls._MAX_URL_CHARS or any(char.isspace() for char in url):
            return None
        return url

    @staticmethod
    def _api_error(error: httpx2.HTTPStatusError) -> str:
        """SearchApi's own `error` message from a failed response, if it sent one."""
        try:
            body: object = error.response.json()
        except ValueError:
            return ''
        message = (mapping(body) or {}).get('error')
        return message if isinstance(message, str) else ''

    @staticmethod
    def _recoverable(
        fn: Callable[Concatenate[_SelfT, _P], Awaitable[_R]],
    ) -> Callable[Concatenate[_SelfT, _P], Awaitable[_R]]:
        """Turn failures the model can work around into `ModelRetry`, and configuration errors into `UserError`.

        Pydantic AI feeds `ModelRetry` back to the model as a retry prompt; any
        other exception aborts the run. A rate limit, a 5xx, a rejected query,
        a network failure or a malformed body can pass on a later attempt, so
        they become retries. A 401, 402 or 403 means a bad key or an account
        out of credits, which the model cannot fix, so it raises `UserError`.
        """
        config_statuses = frozenset({401, 402, 403})

        @functools.wraps(fn)
        async def wrapper(self: _SelfT, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return await fn(self, *args, **kwargs)
            except httpx2.HTTPStatusError as error:
                status = error.response.status_code
                detail = SearchApiSearchToolset._one_line(
                    SearchApiSearchToolset._api_error(error), SearchApiSearchToolset._MAX_ERROR_CHARS
                )
                summary = f'SearchApi request failed with HTTP {status}' + (f': {detail}' if detail else '.')
                if status in config_statuses:
                    raise UserError(f'{summary} Check the SearchApi API key and account.') from error
                if status == 429:
                    raise ModelRetry(f'{summary} Wait before searching again.') from error
                raise ModelRetry(summary) from error
            except httpx2.HTTPError as error:
                raise ModelRetry(f'SearchApi request failed: {error}') from error
            except TimeoutError as error:
                raise ModelRetry('SearchApi request timed out.') from error
            except MalformedResponse as error:
                raise ModelRetry(f'SearchApi returned a malformed response: {error}') from error

        return wrapper

    async def _resolved(self, tokens: list[str]) -> Mapping[str, str]:
        """Destinations for redirect links, or none when resolving fails: the redirect still works."""
        if not tokens or not self._resolve_links:
            return {}
        try:
            return await self._client.resolve_links(tokens)
        except (httpx2.HTTPError, TimeoutError, MalformedResponse):
            return {}

    def _answer_box(self, payload: Mapping[str, object], sources: dict[str, str | None]) -> str | None:
        box = mapping(payload.get('answer_box'))
        if box is None:
            return None
        answer = self._one_line(box.get('answer') or box.get('snippet') or '', self._MAX_ANSWER_CHARS)
        if not answer:
            return None
        line = f'Answer box: {answer}'
        result = mapping(box.get('organic_result'))
        if result is not None and (url := self._usable_url(result.get('link'))):
            sources.setdefault(url, self._one_line(result.get('title') or '', self._MAX_TITLE_CHARS) or None)
            line += f'\n   {url}'
        return line

    def _knowledge_graph(self, payload: Mapping[str, object], sources: dict[str, str | None]) -> str | None:
        graph = mapping(payload.get('knowledge_graph'))
        if graph is None:
            return None
        title = self._one_line(graph.get('title') or '', self._MAX_TITLE_CHARS)
        if not title:
            return None
        kind = self._one_line(graph.get('type') or '', self._MAX_TITLE_CHARS)
        description = self._one_line(graph.get('description') or '', self._MAX_ANSWER_CHARS)
        line = (
            f'Knowledge graph: {title}' + (f' ({kind})' if kind else '') + (f': {description}' if description else '')
        )
        source = mapping(graph.get('source'))
        if source is not None and (url := self._usable_url(source.get('link'))):
            sources.setdefault(url, title)
            line += f'\n   {url}'
        return line

    @_recoverable
    async def web_search(self, query: str) -> ToolReturn[str]:
        """Search with the configured SearchApi engine and return the top results.

        Args:
            query: The search query. Google operators such as `site:` and
                quoted phrases work.

        Returns:
            The top results, each with title, URL, and snippet.
        """
        payload = await self._client.search({**self._params, 'q': query})

        entries: list[tuple[str, Mapping[str, object]]] = []
        tokens: list[str] = []
        for raw in items(payload.get('organic_results')):
            result = mapping(raw)
            if result is None:
                continue
            url = self._usable_url(result.get('link'))
            if url is None:
                continue
            entries.append((url, result))
            token = result.get('link_token')
            if isinstance(token, str) and token:
                tokens.append(token)
            if len(entries) == self._num_results:
                break
        destinations = await self._resolved(tokens)

        sources: dict[str, str | None] = {}
        blocks = [
            block
            for block in (self._answer_box(payload, sources), self._knowledge_graph(payload, sources))
            if block is not None
        ]
        for index, (link, result) in enumerate(entries, start=1):
            token = result.get('link_token')
            url = self._usable_url(destinations.get(token)) if isinstance(token, str) else None
            url = url or link
            title = self._one_line(result.get('title') or '', self._MAX_TITLE_CHARS) or None
            sources[url] = title
            lines = [f'{index}. {title or url}', f'   {url}']
            byline = ' | '.join(
                text
                for text in (
                    self._one_line(result.get('source') or '', self._MAX_TITLE_CHARS),
                    self._one_line(result.get('date') or '', self._MAX_TITLE_CHARS),
                )
                if text
            )
            if byline:
                lines.append(f'   {byline}')
            snippet = self._one_line(result.get('snippet') or '', self._MAX_SNIPPET_CHARS)
            if snippet:
                lines.append(f'   {snippet}')
            blocks.append('\n'.join(lines))

        source_list = [SearchApiSource(url=url, title=title) for url, title in sources.items()]
        if not blocks:
            message = f'No results found for {query!r}.'
            error = payload.get('error')
            if isinstance(error, str) and error.strip():
                message += f' SearchApi said: {self._one_line(error, self._MAX_ERROR_CHARS)}'
            return ToolReturn(message, metadata={'sources': source_list})
        return ToolReturn('\n\n'.join(blocks), metadata={'sources': source_list})
