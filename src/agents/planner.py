from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.graph.state import AgentState
import json

llm = ChatOpenAI(model="gpt-4o", temperature=0.2)

SYSTEM_PROMPT = """You are a research planning expert. Your ONLY job is to decompose a research topic into subtopics and generate precise search queries.

Output JSON only — no explanation, no preamble.

Format:
{
  "subtopics": ["subtopic 1", "subtopic 2", ...],
  "search_queries": ["query 1", "query 2", ...]
}

Rules:
- 3–5 subtopics for "brief", 5–8 for "detailed", 8–12 for "comprehensive"
- Each subtopic gets 2–3 search queries
- Queries should be specific and distinct — avoid overlapping
- Prefer queries that would return technical, primary sources"""


async def planner_node(state: AgentState) -> dict:
    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Topic: {state['topic']}\nDepth: {state['depth']}"),
    ])

    parsed = json.loads(response.content)
    return {
        "subtopics": parsed["subtopics"],
        "search_queries": parsed["search_queries"],
    }
