"""Serve a deterministic OpenAI-compatible model for Docker lifecycle acceptance tests."""

import asyncio
import json
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()
active_requests = 0
failures_seen = set()


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "acceptance-model", "object": "model"}]}


@app.get("/test/state")
async def state():
    return {"active_requests": active_requests}


@app.post("/v1/chat/completions")
async def reply(request: Request):
    global active_requests
    payload = await request.json()
    messages = payload["messages"]
    user = next(
        (message.get("content", "") for message in reversed(messages) if message["role"] == "user"),
        "",
    )
    if "acceptance_fail_once" in user and user not in failures_seen:
        failures_seen.add(user)
        return JSONResponse(
            {"error": {"message": "Deterministic test rejection", "type": "invalid_request_error"}},
            status_code=400,
        )
    active_requests += 1
    try:
        if "acceptance_slow" in user or "acceptance_interrupt" in user:
            await asyncio.sleep(4)
        message = {"role": "assistant", "content": "Acceptance answer."}
        finish_reason = "stop"
        if "Respond ONLY with a single letter:" in user:
            message["content"] = "A"
        elif messages[-1]["role"] == "tool":
            message["content"] = "Retrieved document: " + str(messages[-1]["content"])[:1000]
        elif "acceptance_rag" in user and payload.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_" + uuid4().hex,
                        "type": "function",
                        "function": {
                            "name": "retrieve_context",
                            "arguments": json.dumps(
                                {"query": "acceptance document marker", "k_returns": 4}
                            ),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            message["content"] += " seed=" + str(payload.get("seed", 0))
        return {
            "id": "chatcmpl-" + uuid4().hex,
            "object": "chat.completion",
            "created": 1,
            "model": payload.get("model", "acceptance-model"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
    finally:
        active_requests -= 1
