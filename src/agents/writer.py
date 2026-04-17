from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.graph.state import AgentState

llm = ChatOpenAI(model="gpt-4o", temperature=0.3, streaming=True)

SYSTEM_PROMPT = """You are a technical writer producing structured research reports.

Rules:
- Write from the source summaries provided. Do not add information not present in the sources.
- Cite every factual claim using [source N] notation.
- Structure: Executive Summary → Key Findings (by subtopic) → Analysis → Conclusion
- Executive Summary: 100–150 words
- Each Key Finding section: 200–300 words
- Analysis: synthesis and implications, 200–300 words
- Conclusion: 100–150 words
- Use markdown formatting"""


async def writer_node(state: AgentState) -> dict:
    summaries_block = "\n\n".join(
        f"[source {i+1}] {summary}"
        for i, summary in enumerate(state["source_summaries"])
    )

    feedback_block = ""
    if state.get("critic_feedback") and state.get("revision_count", 0) > 0:
        feedback_block = f"\n\nPrevious draft feedback to address:\n{state['critic_feedback']}"

    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Research topic: {state['topic']}\n\n"
            f"Subtopics to cover: {', '.join(state['subtopics'])}\n\n"
            f"Source summaries:\n{summaries_block}"
            f"{feedback_block}"
        )),
    ])

    return {"draft_report": response.content}
