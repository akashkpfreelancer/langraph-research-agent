# LangGraph Research Agent

A multi-agent research system built with LangGraph — takes a topic, autonomously searches the web, reads sources, synthesizes findings, and produces structured reports. This repo demonstrates the agent graph design, tool use patterns, and streaming architecture I use in production AI agent systems.

> Built by [Akash Patel](https://akashcodecafe.tech) — AI/ML Engineer specializing in AI agents, RAG systems, and production AI pipelines.

---

## Architecture

```mermaid
stateDiagram-v2
    [*] --> Planner: user submits topic

    Planner --> Researcher: research_plan (subtopics + queries)
    Researcher --> Researcher: iterate queries (max 5 rounds)
    Researcher --> HumanCheckpoint: sources collected

    HumanCheckpoint --> Writer: approved
    HumanCheckpoint --> Researcher: rejected (refine queries)

    Writer --> Critic: draft report
    Critic --> Writer: needs_revision (feedback)
    Critic --> Formatter: approved

    Formatter --> [*]: final structured report (MD / JSON)
```

```mermaid
flowchart LR
    subgraph Tools
        WebSearch["Web Search\n(Tavily API)"]
        PDFReader["PDF Reader\n(pypdf)"]
        WikiFetch["Wikipedia\n(wikipediaapi)"]
        CodeExec["Code Executor\n(sandboxed)"]
    end

    subgraph Agents
        Planner["Planner Agent\nBreaks topic into subtopics\nGenerates search queries"]
        Researcher["Researcher Agent\nExecutes searches\nExtracts key information\nDeduplicates sources"]
        Writer["Writer Agent\nSynthesizes findings\nStructured report format\nCitation inline"]
        Critic["Critic Agent\nFactual accuracy check\nGap analysis\nImprovement feedback"]
    end

    Planner -->|query list| Researcher
    Researcher <-->|tool calls| Tools
    Researcher -->|source summaries| Writer
    Writer -->|draft| Critic
    Critic -->|feedback| Writer
```

---

## Why Multi-Agent Over Single-Agent

A single agent that plans, searches, writes, and critiques its own work produces inconsistent quality — the model can't effectively evaluate what it just wrote.

Separating concerns into distinct agents with different system prompts produces measurably better output:
- **Planner** is optimized for decomposition, not writing
- **Researcher** is constrained to extraction only — it cannot synthesize or conclude
- **Writer** receives clean source summaries, not raw search results
- **Critic** has an explicit adversarial role — it's *supposed* to find flaws

The human checkpoint between Research and Writing is non-negotiable for production use. It catches hallucinated sources and out-of-scope research before it propagates into the report.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full agent design rationale.

---

## Performance (production reference)

| Metric | Value |
|--------|-------|
| Average report generation time | 45–90 seconds |
| Source documents processed per run | 8–15 |
| Revision loops (Critic → Writer) | 1.2 average |
| Factual accuracy (human eval, 50 reports) | 94% |
| User satisfaction score | 4.6/5 |

---

## Project Structure

```
langraph-research-agent/
├── src/
│   ├── agents/
│   │   ├── planner.py           # Decomposes topic into subtopics + queries
│   │   ├── researcher.py        # Executes searches, extracts, deduplicates
│   │   ├── writer.py            # Synthesizes findings into structured report
│   │   └── critic.py            # Evaluates draft, returns structured feedback
│   ├── tools/
│   │   ├── web_search.py        # Tavily search wrapper with result cleaning
│   │   ├── pdf_reader.py        # URL → PDF → text extraction
│   │   └── wikipedia.py         # Wikipedia article fetcher + summarizer
│   ├── graph/
│   │   ├── state.py             # TypedDict AgentState definition
│   │   ├── graph.py             # LangGraph StateGraph assembly
│   │   └── checkpoints.py       # Human-in-the-loop interrupt config
│   ├── api/
│   │   ├── main.py              # FastAPI app
│   │   ├── routes/
│   │   │   └── research.py      # POST /research, GET /research/{id}/stream
│   │   └── streaming.py         # SSE token streaming from graph events
│   └── schemas/
│       ├── input.py             # ResearchRequest schema
│       └── output.py            # ReportOutput schema (MD + JSON)
├── scripts/
│   └── run_cli.py               # CLI entrypoint for local testing
├── docs/
│   └── diagrams/
├── ARCHITECTURE.md
├── pyproject.toml
├── .env.example
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/akashkpfreelancer/langraph-research-agent
cd langraph-research-agent

cp .env.example .env
# Fill in OPENAI_API_KEY, TAVILY_API_KEY

pip install -e ".[dev]"

# Run via CLI (interactive, with human checkpoint)
python scripts/run_cli.py --topic "Production challenges with LLM fine-tuning in 2025"

# Or start the API
uvicorn src.api.main:app --reload
```

**API usage:**
```bash
# Submit research task
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "LangGraph vs AutoGen for multi-agent systems", "depth": "detailed"}'

# Stream the output (SSE)
curl -N http://localhost:8000/research/{id}/stream
```

---

## Agent State Design

All agents share a typed state object that flows through the graph:

```python
class AgentState(TypedDict):
    topic: str
    subtopics: list[str]
    search_queries: list[str]
    raw_sources: list[Source]
    source_summaries: list[str]
    draft_report: str
    critic_feedback: str
    final_report: str
    revision_count: int
    human_approved: bool
    metadata: ReportMetadata
```

State is immutable per step — each agent receives the full state and returns only the keys it modifies. This makes the graph deterministic and debuggable.

---

## Human-in-the-Loop Checkpoint

The graph pauses after the Research phase and presents sources to the user before writing begins:

```
[CHECKPOINT] Research complete. 12 sources collected.
Subtopics covered: LangGraph architecture, AutoGen comparison, production use cases
Approve to continue? [y/n/refine]:
```

In the API version, this sends a webhook and waits for a `/research/{id}/approve` call. The graph state is persisted to SQLite between the interrupt and resume.

---

## In Production, This Also Includes

- Report caching (same topic within 24h returns cached result with freshness indicator)
- Source credibility scoring (prefers academic papers, official docs over blogs)
- Parallel research execution (subtopics researched concurrently, then merged)
- Report versioning (client can request regeneration; all versions stored)
- Export to PDF, DOCX, Notion, Confluence via adapter pattern
- Cost tracking per run (token counts per agent, total API spend)

---

## Related

- [Portfolio: akashcodecafe.tech](https://akashcodecafe.tech)
- [Live Demo: AI Playground](https://akashcodecafe.tech/#playground)
- [Contact for project work](https://akashcodecafe.tech/#contact)
