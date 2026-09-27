"""Probe Gemini web search sources and history replay against the live Gemini API.

Run with `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) set:

    uv run python scripts/probe_gemini_web_search.py

Set `GOOGLE_WEB_SEARCH_MODEL` to try another Gemini model.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Literal

from google.genai import Client
from google.genai.types import GenerateContentConfig, GoogleSearch, Tool
from pydantic import TypeAdapter

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import ModelResponse, NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.native_tools import WebSearchTool

SearchShape = Literal['explicit', 'legacy', 'none']


@dataclass
class RawStreamEvidence:
    """Grounding metadata observed in the Gemini SDK stream."""

    chunk_count: int
    first_text_chunk: int | None
    first_grounding_chunk: int | None
    query_count: int
    source_count: int


async def inspect_raw_stream(model: str, prompt: str) -> RawStreamEvidence:
    """Call Gemini directly so late grounding metadata can be compared with Pydantic AI's stream."""
    api_key = os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
    assert api_key is not None
    client = Client(api_key=api_key)
    # `google-genai`'s `ContentUnionDict` annotation includes an unknown type.
    stream = await client.aio.models.generate_content_stream(  # pyright: ignore[reportUnknownMemberType]
        model=model,
        contents=prompt,
        config=GenerateContentConfig(
            tools=[Tool(google_search=GoogleSearch())],
            system_instruction='Use Google Search before answering. Give a short answer with a source URL.',
        ),
    )
    first_text_chunk = None
    first_grounding_chunk = None
    query_count = 0
    source_count = 0
    chunk_count = 0
    async for chunk in stream:
        candidate = chunk.candidates[0] if chunk.candidates else None
        if candidate is None:
            continue
        if (
            first_text_chunk is None
            and candidate.content
            and candidate.content.parts
            and any(part.text for part in candidate.content.parts)
        ):
            first_text_chunk = chunk_count
        if metadata := candidate.grounding_metadata:
            if metadata.web_search_queries or metadata.grounding_chunks:
                if first_grounding_chunk is None:
                    first_grounding_chunk = chunk_count
                query_count = max(query_count, len(metadata.web_search_queries or []))
                source_count = max(source_count, len(metadata.grounding_chunks or []))
        chunk_count += 1
    return RawStreamEvidence(
        chunk_count=chunk_count,
        first_text_chunk=first_text_chunk,
        first_grounding_chunk=first_grounding_chunk,
        query_count=query_count,
        source_count=source_count,
    )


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

    raw_stream = await inspect_raw_stream(model, prompt)
    print(
        'Raw Gemini stream:',
        f'chunks={raw_stream.chunk_count}; first text={raw_stream.first_text_chunk}; '
        f'first grounding={raw_stream.first_grounding_chunk}; queries={raw_stream.query_count}; '
        f'sources={raw_stream.source_count}',
    )
    if expected_stream == 'none' and raw_stream.source_count:
        print('DEMONSTRATED: Gemini sent late grounding metadata that Pydantic AI did not expose in the stream.')


if __name__ == '__main__':
    asyncio.run(main())
