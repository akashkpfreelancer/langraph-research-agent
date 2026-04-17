# Architecture Decision Record

## Why LangGraph Over a Simple Chain

A simple LangChain chain (retrieve → prompt → generate) works for demos. It fails for production because:

1. **No state management** — can't pause, resume, or branch based on intermediate results
2. **No retry logic** — if research is insufficient, there's no mechanism to loop
3. **No human oversight** — once started, the chain runs to completion regardless of quality
4. **No parallelism** — subtopics must be researched sequentially

LangGraph models the agent workflow as a directed graph with typed state. Each node is a function that receives the full state and returns a partial update. Edges can be conditional — the Critic can route back to the Writer or forward to Formatter based on its evaluation.

---

## Agent Responsibility Separation

Each agent has a tightly scoped system prompt. Scope creep between agents is the primary cause of inconsistent output quality.

| Agent | Allowed | Not Allowed |
|-------|---------|-------------|
| Planner | Decompose topic, generate queries | Search, write, evaluate |
| Researcher | Search, extract, summarize sources | Draw conclusions, synthesize |
| Writer | Synthesize, structure, write | Search, factual evaluation |
| Critic | Evaluate accuracy, identify gaps | Rewrite, search |

The Researcher is explicitly constrained to extraction — it summarizes what sources say, not what they mean. Synthesis is exclusively the Writer's job.

---

## Human Checkpoint Design

The interrupt after Research serves two purposes:

1. **Source verification** — catches hallucinated or irrelevant sources before they become citations in the report
2. **Scope confirmation** — client can redirect the research before writing begins

In the CLI, this is an interactive prompt. In the API, the graph serializes its state to a persistent checkpoint store and emits a webhook. The graph resumes when the client calls the approve endpoint.

State is serialized using LangGraph's built-in SQLite checkpointer. A Redis-backed checkpointer is used in production for horizontal scaling.

---

## Streaming Architecture

Clients expect to see progress during a 45–90 second research run. The API streams three event types:

```
event: agent_start
data: {"agent": "planner", "message": "Decomposing topic into subtopics..."}

event: tool_call
data: {"tool": "web_search", "query": "LangGraph vs AutoGen production 2025"}

event: token
data: {"text": "LangGraph provides "}

event: complete
data: {"report_id": "abc123", "word_count": 1240}
```

Each LangGraph node emits events via `astream_events`. The FastAPI SSE endpoint proxies these directly to the client with no buffering.

---

## Revision Loop Termination

The Critic → Writer loop has two termination conditions:

1. Critic returns `approved` status
2. `revision_count` reaches the configured maximum (default: 3)

On max revisions, the system returns the best draft seen (tracked by a quality score the Critic assigns to each revision) rather than the latest draft. This prevents quality degradation from over-revision.

---

## Tool Design Principles

Each tool returns a structured `ToolResult` rather than raw text:

```python
@dataclass
class ToolResult:
    content: str          # Extracted text
    source_url: str       # Citation URL
    credibility: float    # 0.0–1.0 heuristic score
    retrieved_at: str     # ISO timestamp
    error: str | None     # None if successful
```

The credibility score is a heuristic: academic domains (.edu, arxiv.org) score 0.9+, official documentation 0.85, established tech blogs 0.7, generic web 0.5. The Researcher filters out sources below the configured threshold (default: 0.5) before passing to the Writer.
