"""Give a local Ollama model Google search through SearchApi.

Local models have no native web search, so core `WebSearch` uses the local
tool passed to it. With a hosted model that has native search, the same agent
would use the provider's search instead.

Run it with a SearchApi key and a model pulled into Ollama:

    ollama pull qwen3
    export SEARCHAPI_API_KEY=...
    export OLLAMA_BASE_URL=http://localhost:11434/v1
    uv run --group examples examples/ollama_search.py "What did the latest Python release add?"

Set `OLLAMA_MODEL` to use a different model. Pick one that supports tool calling.
"""

from __future__ import annotations

import os
import sys
from typing import cast

from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.messages import ModelRequest, ToolReturnPart

from pydantic_ai_searchapi import SearchApiSearch, SearchApiSource

search = SearchApiSearch(gl='us', hl='en', num_results=5)

agent = Agent(
    f'ollama:{os.environ.get("OLLAMA_MODEL", "qwen3")}',
    capabilities=[WebSearch(local=search.web_search_tool())],
    instructions=search.get_instructions(),
)


def main() -> None:
    question = ' '.join(sys.argv[1:]) or 'What is the latest stable release of Pydantic AI?'
    result = agent.run_sync(question)
    print(result.output)

    print('\nSources:')
    for message in result.all_messages():
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == 'web_search' and part.metadata:
                sources = cast(list[SearchApiSource], part.metadata['sources'])
                for source in sources:
                    print(f'- {source["title"] or source["url"]}: {source["url"]}')


if __name__ == '__main__':
    main()
