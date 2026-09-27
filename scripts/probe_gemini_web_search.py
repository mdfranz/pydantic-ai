"""Probe Gemini 3 web search sources and history replay against the live Gemini API.

Run with `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) set:

    uv run python scripts/probe_gemini_web_search.py

Set `GOOGLE_WEB_SEARCH_MODEL` to try another Gemini 3 model.
"""

from __future__ import annotations

import asyncio
import os

from pydantic import TypeAdapter

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import ModelResponse, NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.native_tools import WebSearchTool


def check_search_response(response: ModelResponse) -> None:
    """Check the public message shape and print the raw Google payload for inspection."""
    calls = [
        part for part in response.parts if isinstance(part, NativeToolCallPart) and part.tool_name == WebSearchTool.kind
    ]
    returns = [
        part
        for part in response.parts
        if isinstance(part, NativeToolReturnPart) and part.tool_name == WebSearchTool.kind
    ]
    details = response.provider_details or {}
    sources = TypeAdapter(list[dict[str, object]]).validate_python(details.get('web_search_sources'), strict=True)

    print(f'Explicit web search calls: {len(calls)}; returns: {len(returns)}')
    print(f'Grounding sources: {sources!r}')
    print(f'Raw tool response: {[part.content for part in returns]!r}')

    if not calls or not returns:
        raise RuntimeError('Gemini did not return explicit web search tool parts.')
    if {part.tool_call_id for part in calls} != {part.tool_call_id for part in returns}:
        raise RuntimeError('Web search call and return IDs do not match.')
    if not sources:
        raise RuntimeError('No structured web search sources were exposed.')
    if not all(isinstance(source.get('uri'), str) and source['uri'] for source in sources):
        raise RuntimeError('A web search source has no URI.')


async def main() -> None:
    """Run a standard search, a replayed follow-up, and a streamed search."""
    if not (os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')):
        raise SystemExit('Set GOOGLE_API_KEY or GEMINI_API_KEY to run the live probe.')

    model = os.getenv('GOOGLE_WEB_SEARCH_MODEL', 'gemini-3.7-flash')
    agent = Agent(
        f'google:{model}',
        capabilities=[NativeTool(WebSearchTool())],
        instructions='Use Google Search before answering. Give a short answer with a source URL.',
    )
    prompt = 'Search the web for the current Pydantic AI documentation home page title and URL.'

    result = await agent.run(prompt)
    print(f'Standard answer: {result.output[:300]}')
    check_search_response(result.response)

    followup = await agent.run('What was the source URL?', message_history=result.all_messages())
    print(f'Follow-up answer: {followup.output[:300]}')

    async with agent.run_stream(prompt) as streamed:
        answer = await streamed.get_output()
    print(f'Streamed answer: {answer[:300]}')
    check_search_response(streamed.response)


if __name__ == '__main__':
    asyncio.run(main())
