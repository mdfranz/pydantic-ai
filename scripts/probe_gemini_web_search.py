"""Probe Gemini web search sources and history replay against the live Gemini API.

Run with `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) set:

    uv run python scripts/probe_gemini_web_search.py

Set `GOOGLE_WEB_SEARCH_MODEL` to try another Gemini model.
"""

from __future__ import annotations

import asyncio
import os
from typing import Literal

from pydantic import TypeAdapter

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import ModelResponse, NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.native_tools import WebSearchTool

SearchShape = Literal['explicit', 'legacy', 'none']


def inspect_search_response(response: ModelResponse) -> SearchShape:
    """Check tool pairing and report where Google exposed the search sources."""
    calls = [
        part for part in response.parts if isinstance(part, NativeToolCallPart) and part.tool_name == WebSearchTool.kind
    ]
    returns = [
        part
        for part in response.parts
        if isinstance(part, NativeToolReturnPart) and part.tool_name == WebSearchTool.kind
    ]
    details = response.provider_details or {}

    print(f'Web search calls: {len(calls)}; returns: {len(returns)}')

    if {part.tool_call_id for part in calls} != {part.tool_call_id for part in returns}:
        raise RuntimeError('Web search call and return IDs do not match.')

    source_adapter = TypeAdapter(list[dict[str, object]])
    if 'web_search_sources' in details:
        sources = source_adapter.validate_python(details['web_search_sources'], strict=True)
        raw_adapter = TypeAdapter(dict[str, object])
        raw_responses = [raw_adapter.validate_python(part.content, strict=True) for part in returns]
        if not returns or not all('search_suggestions' in content for content in raw_responses):
            raise RuntimeError('An explicit web search return lacks its raw search suggestions.')
        print('Raw tool response keys:', [list(content) for content in raw_responses])
        shape: SearchShape = 'explicit'
    elif returns:
        sources = [source for part in returns for source in source_adapter.validate_python(part.content, strict=True)]
        shape = 'legacy'
    else:
        print('No web search parts or sources exposed.')
        return 'none'

    print(f'{shape.capitalize()} sources: {len(sources)}; titles: {[source.get("title") for source in sources]!r}')
    if not sources:
        raise RuntimeError('No web search sources were exposed.')
    if not all(isinstance(source.get('uri'), str) and source['uri'] for source in sources):
        raise RuntimeError('A web search source has no URI.')
    return shape


async def main() -> None:
    """Run a standard search, a replayed follow-up, and a streamed search."""
    if not (os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')):
        raise SystemExit('Set GOOGLE_API_KEY or GEMINI_API_KEY to run the live probe.')

    model = os.getenv('GOOGLE_WEB_SEARCH_MODEL', 'gemini-3.7-flash')
    expected_static: SearchShape = 'legacy' if model.startswith('gemini-2.') else 'explicit'
    expected_stream: SearchShape = 'none' if model.startswith('gemini-2.') else 'explicit'
    agent = Agent(
        f'google:{model}',
        capabilities=[NativeTool(WebSearchTool())],
        instructions='Use Google Search before answering. Give a short answer with a source URL.',
    )
    prompt = 'Search the web for the current Pydantic AI documentation home page title and URL.'

    result = await agent.run(prompt)
    print(f'Standard answer: {result.output[:300]}')
    static_shape = inspect_search_response(result.response)
    if static_shape != expected_static:
        raise RuntimeError(f'Expected {expected_static} static search response, got {static_shape}.')

    followup = await agent.run('What was the source URL?', message_history=result.all_messages())
    print(f'Follow-up answer: {followup.output[:300]}')

    async with agent.run_stream(prompt) as streamed:
        states = [
            (bool(response.text), bool((response.provider_details or {}).get('web_search_sources')))
            async for response in streamed.stream_response(debounce_by=None)
        ]
        answer = await streamed.get_output()
    print(f'Streamed answer: {answer[:300]}')
    first_text = next((index for index, (has_text, _) in enumerate(states) if has_text), None)
    first_sources = next((index for index, (_, has_sources) in enumerate(states) if has_sources), None)
    print(f'Stream snapshots: {len(states)}; first text: {first_text}; first sources: {first_sources}')
    stream_shape = inspect_search_response(streamed.response)
    if stream_shape != expected_stream:
        raise RuntimeError(f'Expected {expected_stream} streamed search response, got {stream_shape}.')


if __name__ == '__main__':
    asyncio.run(main())
