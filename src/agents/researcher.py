import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.graph.state import AgentState, Source
from src.tools.web_search import web_search
from src.tools.pdf_reader import pdf_reader

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # Mini — extraction only, no synthesis

SYSTEM_PROMPT = """You are a research extraction specialist. Your ONLY job is to extract and summarize information from sources.

Rules:
- Extract only what is explicitly stated in the source. Never infer or conclude.
- Keep each summary to 150–200 words.
- If a source doesn't contain useful information, say "Not relevant."
- Do NOT synthesize across sources."""


async def researcher_node(state: AgentState) -> dict:
    queries = state["search_queries"]
    feedback = state.get("human_feedback")

    # If human rejected and provided feedback, prepend refined queries
    if feedback:
        queries = [feedback] + queries[:3]

    # Run all searches in parallel
    search_tasks = [web_search(q) for q in queries]
    search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

    # Extract PDF sources if found
    sources: list[Source] = []
    for result in search_results:
        if isinstance(result, Exception):
            continue
        for item in result:
            if item["credibility"] >= 0.5:
                sources.append(item)

    # Deduplicate by URL
    seen_urls = set()
    unique_sources = []
    for s in sources:
        if s["url"] not in seen_urls:
            seen_urls.add(s["url"])
            unique_sources.append(s)

    # Summarize each source
    summaries = await asyncio.gather(*[
        _summarize_source(state["topic"], s) for s in unique_sources[:12]
    ])

    return {
        "raw_sources": unique_sources,
        "source_summaries": [s for s in summaries if s != "Not relevant."],
        "human_approved": False,  # Reset for checkpoint
    }


async def _summarize_source(topic: str, source: Source) -> str:
    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Topic: {topic}\n\nSource URL: {source['url']}\n\nContent:\n{source['content'][:3000]}"),
    ])
    return response.content
