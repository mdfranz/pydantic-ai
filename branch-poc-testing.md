# Gemini web search proof of concept testing

Branch: `exploration/gemini-web-search`
Base commit: `a383d75c05419c41cfb1f86adaf43b643b7dcf06`

## Purpose

This branch tests how Pydantic AI exposes Google Search grounding from Gemini models.
It adds a proof-of-concept for explicit Gemini 3 search responses and a live probe that
compares Pydantic AI's streamed response with Gemini's raw SDK stream.

The implementation stores sources from explicit Gemini 3 web searches in
`ModelResponse.provider_details['web_search_sources']`. It preserves the original
`NativeToolReturnPart.content` payload for message-history replay.

## Run the probe

Set either `GOOGLE_API_KEY` or `GEMINI_API_KEY`, then choose a model:

```bash
GOOGLE_WEB_SEARCH_MODEL=gemini-2.5-flash uv run python scripts/probe_gemini_web_search.py
```

The probe performs four live requests:

1. A regular search request.
2. A follow-up request using the first result's message history.
3. A streamed search through Pydantic AI.
4. A direct Gemini SDK stream with the same model and prompt.

It checks search call/return IDs, source shapes, raw explicit-tool payloads, history replay,
and the relative order of text and grounding metadata.

## Live results

The following models were tested against the Gemini Developer API on 2026-09-26.

| Model | Regular Pydantic AI response | Streamed Pydantic AI response | Raw Gemini SDK stream |
| --- | --- | --- | --- |
| `gemini-2.5-flash` | Legacy search call and return with web sources | Text only; no search parts or sources | Text before grounding metadata; sources present |
| `gemini-2.5-pro` | Legacy search call and return with web sources | Text only; no search parts or sources | Text before grounding metadata; sources present |
| `gemini-3.7-flash` | Explicit matched search calls and returns; sources in `provider_details` | Explicit calls and returns; sources in `provider_details` after text | Not run |
| `gemini-3.8-flash` | Explicit matched search calls and returns; sources in `provider_details` | Explicit calls and returns; sources in `provider_details` after text | Not run |

The number of searches and sources varies between runs because Gemini chooses the queries.
Every tested regular response accepted a follow-up request using its returned message history.

## Confirmed Gemini 2.5 streaming gap

On a live `gemini-2.5-flash` run, the Pydantic AI stream reported:

```text
Stream snapshots: 4; first text: 0; first sources: None
```

The direct Gemini SDK stream for the same model and prompt reported:

```text
Raw Gemini stream: chunks=3; first text=0; first grounding=2; queries=2; sources=1
DEMONSTRATED: Gemini sent late grounding metadata that Pydantic AI did not expose in the stream.
```

`gemini-2.5-pro` showed the same ordering: text in its first chunk and grounding metadata in
its final chunk. This confirms that the missing streamed sources are a Pydantic AI behavior,
not an absence of provider grounding.

## What this branch changes

- Explicit Gemini 3 sources are available from `ModelResponse.provider_details` without
  replacing Google's raw `tool_response` payload.
- Explicit Gemini 3 sources remain available after streaming completes, even when grounding
  arrives after answer text.
- The live probe documents the different legacy Gemini 2.5 and explicit Gemini 3 response
  shapes.

## Not addressed

- Exposing Gemini 2.5 late grounding metadata in Pydantic AI's public streaming response.
- Missing or mismatched Google tool IDs. The observed live explicit calls had matching IDs.
- Search constraints such as `allowed_domains`, `blocked_domains`, `max_uses`, and location.
- Repeated grounding metadata across multiple stream chunks.

The direct SDK comparison uses a separate Gemini request, so it demonstrates the provider's
late-grounding response shape. It does not compare identical request payloads byte for byte.
