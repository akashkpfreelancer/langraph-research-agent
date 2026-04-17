import uuid
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from src.graph.graph import research_graph

app = FastAPI(title="LangGraph Research Agent API", version="1.0.0")


class ResearchRequest(BaseModel):
    topic: str
    depth: str = "detailed"  # brief | detailed | comprehensive


class ApproveRequest(BaseModel):
    approved: bool
    feedback: str | None = None


@app.post("/research")
async def start_research(req: ResearchRequest):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Run graph until the human checkpoint interrupt
    initial_state = {
        "topic": req.topic,
        "depth": req.depth,
        "revision_count": 0,
        "human_approved": False,
    }

    async for event in research_graph.astream(initial_state, config=config):
        pass  # Run until interrupt

    # Return thread_id for the client to poll/approve
    state = research_graph.get_state(config)
    return {
        "thread_id": thread_id,
        "status": "awaiting_approval",
        "subtopics": state.values.get("subtopics", []),
        "sources_collected": len(state.values.get("raw_sources", [])),
    }


@app.post("/research/{thread_id}/approve")
async def approve_research(thread_id: str, req: ApproveRequest):
    config = {"configurable": {"thread_id": thread_id}}

    research_graph.update_state(config, {
        "human_approved": req.approved,
        "human_feedback": req.feedback,
    })

    return {"status": "resumed", "approved": req.approved}


@app.get("/research/{thread_id}/stream")
async def stream_report(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    async def event_generator():
        async for event in research_graph.astream_events(None, config=config, version="v2"):
            kind = event["event"]
            if kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"].content
                if chunk:
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"
            elif kind == "on_chain_start":
                node = event.get("name", "")
                if node in ("writer", "critic", "planner", "researcher"):
                    yield f"data: {json.dumps({'type': 'agent_start', 'agent': node})}\n\n"
            elif kind == "on_chain_end" and event.get("name") == "formatter":
                state = research_graph.get_state(config)
                yield f"data: {json.dumps({'type': 'complete', 'metadata': state.values.get('metadata', {})})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/research/{thread_id}")
async def get_report(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = research_graph.get_state(config)
    if not state:
        raise HTTPException(status_code=404, detail="Research session not found")
    return {
        "final_report": state.values.get("final_report"),
        "metadata": state.values.get("metadata"),
    }
