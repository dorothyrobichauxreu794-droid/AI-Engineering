"""HTTP 服务：/ask 与 /ask/stream（SSE）。"""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_assistant.rag.pipeline import answer, stream_answer

app = FastAPI(title="RAG 知识助手", version="0.1.0")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return answer(request.question)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    def event_stream():
        for piece in stream_answer(request.question):
            yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    uvicorn.run("rag_assistant.api.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
