from tavily import AsyncTavilyClient
from src.graph.state import Source
from datetime import datetime, timezone
import os

_client = AsyncTavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Credibility heuristics by domain pattern
CREDIBILITY_MAP = {
    "arxiv.org": 0.95,
    "scholar.google": 0.92,
    ".edu": 0.90,
    "github.com": 0.80,
    "docs.": 0.85,
    "openai.com": 0.88,
    "anthropic.com": 0.88,
    "huggingface.co": 0.82,
}


def _score_credibility(url: str) -> float:
    for pattern, score in CREDIBILITY_MAP.items():
        if pattern in url:
            return score
    return 0.55  # Default for generic web


async def web_search(query: str, max_results: int = 5) -> list[Source]:
    try:
        results = await _client.search(
            query=query,
            max_results=max_results,
            include_raw_content=True,
        )
    except Exception:
        return []

    sources = []
    for r in results.get("results", []):
        url = r.get("url", "")
        content = r.get("raw_content") or r.get("content", "")
        if not content:
            continue
        sources.append(Source(
            url=url,
            content=content[:4000],  # Cap per source to control token usage
            credibility=_score_credibility(url),
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        ))

    return sources
