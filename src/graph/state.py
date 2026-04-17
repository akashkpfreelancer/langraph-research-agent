from typing import TypedDict, Annotated
import operator


class Source(TypedDict):
    url: str
    content: str
    credibility: float
    retrieved_at: str


class AgentState(TypedDict):
    # Input
    topic: str
    depth: str  # "brief" | "detailed" | "comprehensive"

    # Planner output
    subtopics: list[str]
    search_queries: list[str]

    # Researcher output
    raw_sources: Annotated[list[Source], operator.add]  # append-only across parallel branches
    source_summaries: list[str]

    # Human checkpoint
    human_approved: bool
    human_feedback: str | None

    # Writer output
    draft_report: str
    revision_count: int
    best_draft: str
    best_draft_score: float

    # Critic output
    critic_feedback: str
    critic_score: float  # 0.0–1.0
    critic_decision: str  # "approved" | "needs_revision"

    # Final output
    final_report: str
    metadata: dict
