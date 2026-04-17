from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from src.graph.state import AgentState
from src.agents.planner import planner_node
from src.agents.researcher import researcher_node
from src.agents.writer import writer_node
from src.agents.critic import critic_node


def route_after_critic(state: AgentState) -> str:
    if state["critic_decision"] == "approved":
        return "formatter"
    if state["revision_count"] >= 3:
        # Max revisions reached — return best draft seen
        return "formatter"
    return "writer"


def route_after_checkpoint(state: AgentState) -> str:
    if state["human_approved"]:
        return "writer"
    return "researcher"  # Loop back with human_feedback injected


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("formatter", format_report)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")

    # Human-in-the-loop interrupt after research
    graph.add_conditional_edges(
        "researcher",
        route_after_checkpoint,
        {"writer": "writer", "researcher": "researcher"},
    )

    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"formatter": "formatter", "writer": "writer"},
    )
    graph.add_edge("formatter", END)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_after=["researcher"],  # Pause for human approval
    )


def format_report(state: AgentState) -> dict:
    # Use best draft if revision loop maxed out
    report = (
        state["draft_report"]
        if state["critic_decision"] == "approved"
        else state["best_draft"]
    )
    return {
        "final_report": report,
        "metadata": {
            "topic": state["topic"],
            "sources_used": len(state["raw_sources"]),
            "revisions": state["revision_count"],
            "final_score": state["critic_score"],
        },
    }


# Default graph with SQLite checkpoint persistence
memory = SqliteSaver.from_conn_string("./checkpoints.db")
research_graph = build_graph(checkpointer=memory)
