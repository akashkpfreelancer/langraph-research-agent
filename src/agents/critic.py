from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.graph.state import AgentState
import json

llm = ChatOpenAI(model="gpt-4o", temperature=0)

SYSTEM_PROMPT = """You are an adversarial reviewer. Your job is to find flaws in research reports.

Evaluate on four dimensions:
1. Factual accuracy — are all claims supported by the source summaries provided?
2. Coverage gaps — are important subtopics missing or underdeveloped?
3. Logical consistency — are there contradictions or unsupported conclusions?
4. Citation completeness — are factual claims properly cited?

Output JSON only:
{
  "score": 0.0–1.0,
  "decision": "approved" | "needs_revision",
  "feedback": "specific, actionable feedback for the writer"
}

Approve (score >= 0.85) only when the report is factually solid and well-covered.
Be specific in feedback — "improve the section on X by adding Y" not "needs more detail"."""


async def critic_node(state: AgentState) -> dict:
    context = "\n\n".join(state["source_summaries"][:10])

    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Source summaries:\n{context}\n\n"
            f"Draft report:\n{state['draft_report']}"
        )),
    ])

    parsed = json.loads(response.content)
    score = float(parsed["score"])

    # Track best draft across revision loops
    best_score = state.get("best_draft_score", 0.0)
    updates = {
        "critic_feedback": parsed["feedback"],
        "critic_score": score,
        "critic_decision": parsed["decision"],
        "revision_count": state.get("revision_count", 0) + 1,
    }
    if score > best_score:
        updates["best_draft"] = state["draft_report"]
        updates["best_draft_score"] = score

    return updates
