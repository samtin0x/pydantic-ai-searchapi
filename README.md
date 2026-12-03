# pydantic-ai-searchapi

A [Pydantic AI](https://ai.pydantic.dev) capability that gives agents Google search through
[SearchApi](https://www.searchapi.io).

`SearchApiSearch` adds one tool, `web_search(query)`, which returns the top Google (or Google News)
results with title, URL, source, date and snippet, plus Google's answer box and knowledge graph
summary when the page has one. Country, language, location, time period and SafeSearch are set by
you in code; the model only picks the query.

It follows the shape of Pydantic AI Harness's `KeenableSearch`, so it can be swapped in for it or
passed to core `WebSearch(local=...)` as the search tool for models without native search, such as
local models served by Ollama.

## Install

```bash
pip install pydantic-ai-searchapi
```

or `uv add pydantic-ai-searchapi`. It depends on `pydantic-ai-slim` and `httpx2`, which
`pydantic-ai-slim` already uses, so nothing else is pulled in.

Get an API key from [searchapi.io](https://www.searchapi.io) and export it:

```bash
export SEARCHAPI_API_KEY='...'
```

## Quickstart

With a hosted model:

```python
from pydantic_ai import Agent
from pydantic_ai_searchapi import SearchApiSearch

agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[SearchApiSearch(gl='us', hl='en')])
result = agent.run_sync('What changed in the latest Python release? Cite your sources.')
print(result.output)
```

The capability also adds short instructions to the system prompt: search broadly, cite the URLs
you relied on, and treat results as untrusted data.

### Local models with Ollama

Local models have no native search. Core `WebSearch` uses the provider's native search when the
model has it, and otherwise falls back to the tool you pass as `local`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch
from pydantic_ai_searchapi import SearchApiSearch

search = SearchApiSearch(gl='de', hl='de', num_results=5)

agent = Agent(
    'ollama:qwen3',  # set OLLAMA_BASE_URL=http://localhost:11434/v1
    capabilities=[WebSearch(local=search.web_search_tool())],
    instructions=search.get_instructions(),
)
print(agent.run_sync('Wer hat die letzte Bundestagswahl gewonnen?').output)
```

`web_search_tool()` returns only the tool, so pass `get_instructions()` yourself if you want the
search guidance. A runnable version is in [`examples/ollama_search.py`](examples/ollama_search.py).

## What the tool returns

```text
Answer box: The earth's spin axis is tilted with respect to its orbital plane...
   https://www.weather.gov/lmk/seasons

1. Why Do We Have Seasons? - National Weather Service
   https://www.weather.gov/lmk/seasons
   National Weather Service (.gov)
   The earth's spin axis is tilted with respect to its orbital plane...
```

The tool returns a `ToolReturn`. Its `metadata['sources']` is a list of `{'url': ..., 'title': ...}`
dicts for every result, answer box and knowledge graph link shown, so your app can render
citations from `ToolReturnPart.metadata` without parsing the text. The shape matches
`KeenableSearch`'s.

Titles, snippets and answers are collapsed onto one line and length-capped, and results whose URL
is missing, contains whitespace or is longer than 2,048 characters are skipped.

## Configuration

```python
SearchApiSearch(
    engine='google_news',
    num_results=8,
    gl='gb',
    hl='en',
    location='London,England,United Kingdom',
    time_period='last_day',
)
```

| Field | Default | What it does |
|---|---|---|
| `engine` | `'google'` | `'google'` for web results, `'google_news'` for news articles. |
| `num_results` | `5` | Results returned per search, from 1 to 10. Google returns ten per page and no longer accepts `num`, so this trims the first page. |
| `gl` | `None` | Google country code, such as `'us'` or `'de'`. SearchApi defaults to `'us'`. |
| `hl` | `None` | Interface language code, such as `'en'` or `'fr'`. SearchApi defaults to `'en'`. |
| `location` | `None` | Canonical location to search from, such as `'Austin,Texas,United States'`. See SearchApi's Locations API. |
| `time_period` | `None` | `'last_1_minute'`, `'last_5_minutes'`, `'last_15_minutes'`, `'last_30_minutes'`, `'last_hour'`, `'last_day'`, `'last_week'`, `'last_month'` or `'last_year'`. `google_news` accepts `'last_hour'` and longer. |
| `safe` | `None` | SafeSearch: `'active'`, `'blur'` or `'off'`. Google engine only; SearchApi defaults to `'blur'`. |
| `resolve_links` | `True` | Turn Google redirect links into destination URLs (see below). |
| `guidance` | `None` | Replaces the default instructions, including the untrusted-content rule. `''` adds none. |
| `api_key` | `None` | SearchApi key. Defaults to `SEARCHAPI_API_KEY`. Ignored when `client` is set. |
| `client` | `None` | A `SearchApiClient` to use instead of the default HTTP client. |

Options left as `None` are not sent, so SearchApi's own defaults apply. A combination SearchApi
would reject, such as `safe` with `google_news`, raises `ValueError` when the capability is
created.

## Redirect links

Google serves some result links as `https://www.google.com/goto?url=...` redirects, and on
`google_news` every link is one. SearchApi returns a `link_token` next to each, and its
`google_resolve` engine turns tokens into destination URLs without using search credits.

With `resolve_links=True` the tool resolves them in one extra request after each search. If a
token is not ready, it tries again after the delay SearchApi asks for, up to three attempts and
only while that delay is three seconds or less. A link that does not resolve keeps the redirect,
which still works in a browser, and a failed resolve request never fails the search.

In practice SearchApi often asks for 4 to 30 seconds on fresh links, longer than an agent should
sit waiting, so expect a good share of links (most of them on `google_news`) to come back as
redirects. Set `resolve_links=False` to skip the extra request altogether.

## Errors

- No API key: `UserError` when the agent is built (or when `web_search_tool()` is called).
- HTTP 401, 402 or 403: `UserError` with SearchApi's message. A bad key or an account out of
  credits is something the model can't fix, so the run stops.
- HTTP 429: `ModelRetry`, telling the model to wait before searching again.
- Other HTTP errors, network failures, timeouts (30 seconds per request) and malformed responses:
  `ModelRetry`, so the model can rephrase or try again within its retry budget.
- No results: a normal tool result saying so, including SearchApi's explanation when it gives one.

## Custom client

`HttpSearchApiClient` takes `api_key`, `base_url` (an https URL, for a proxy) and `http_client`
(an `httpx2.AsyncClient` to reuse connections or configure TLS or a proxy). Requests never follow
redirects, so the key stays with the configured host, and the key is sent as a bearer token, never
in the URL.

```python
import httpx2
from pydantic_ai_searchapi import HttpSearchApiClient, SearchApiSearch

http = httpx2.AsyncClient()
SearchApiSearch(client=HttpSearchApiClient(api_key='...', http_client=http))
```

Any object with `search(params)` and `resolve_links(link_tokens)` methods satisfies the
`SearchApiClient` protocol, which is also how the tests use a fake.

## One search tool per agent

The tool is named `web_search`, like the tools of core `WebSearch` and Harness's `KeenableSearch`,
and an agent can't have two tools with the same name. Use one search capability per agent, or wrap
the extra one in core's `PrefixTools`. Two `SearchApiSearch` instances with the same `id` and
different settings raise `UserError`; give the second one its own `id` and a `PrefixTools` wrapper.

## Agent spec (YAML/JSON)

```yaml
# agent.yaml
model: anthropic:claude-sonnet-4-6
capabilities:
  - SearchApiSearch:
      engine: google_news
      gl: us
      time_period: last_week
```

```python
from pydantic_ai import Agent
from pydantic_ai_searchapi import SearchApiSearch

agent = Agent.from_file('agent.yaml', custom_capability_types=[SearchApiSearch])
```

Loading YAML needs PyYAML (`pip install "pydantic-ai-slim[spec]"`). `api_key` and `client` can't
be set from a spec; spec-loaded instances read `SEARCHAPI_API_KEY`.
The package also registers `SearchApiSearch` under the `pydantic_ai.capabilities` entry point
group.

## Development

```bash
uv sync --all-groups
uv run pytest
uv run ruff format --check . && uv run ruff check .
uv run pyright
uv build
```

## License

MIT
