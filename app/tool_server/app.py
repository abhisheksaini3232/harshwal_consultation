from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from tool_server.tools.greet_tool2 import run_greet_tool2
from tool_server.tools.semantic_search import SemanticSearch
from tool_server.tools.summarize_doc import router as summarize_router

app = FastAPI(title="Harshwal Consulting Tool Server", version="1.0.0")
app.include_router(summarize_router)


def structured_error(
    status_code: int,
    error: str,
    *,
    tool: str | None = None,
    details: Any | None = None,
) -> JSONResponse:
    content: dict[str, Any] = {"error": error}
    if tool:
        content["tool"] = tool
    if details is not None:
        content["details"] = details
    return JSONResponse(status_code=status_code, content=content)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language search query")
    top_k: int = Field(5, ge=1, le=20, description="Number of matches to return")


class GreetRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message to inspect for greetings")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    tool_name = request.url.path.strip("/") or None
    return structured_error(
        422,
        "Invalid request payload",
        tool=tool_name,
        details=exc.errors(),
    )


@lru_cache(maxsize=1)
def get_semantic_search() -> SemanticSearch:
    return SemanticSearch()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search_documents")
def search_documents_endpoint(payload: SearchRequest) -> JSONResponse:
    try:
        query = payload.query.strip()
        if not query:
            return structured_error(400, "query must not be blank", tool="search_documents")
        results = get_semantic_search().search_documents(query=query, top_k=payload.top_k)
        return JSONResponse(
            content={
                "tool": "search_documents",
                "results": results,
                "count": len(results),
            }
        )
    except ValueError as exc:
        return structured_error(400, str(exc), tool="search_documents")
    except Exception as exc:  # noqa: BLE001
        return structured_error(500, str(exc), tool="search_documents")


@app.post("/greet_tool2")
def greet_tool2_endpoint(payload: GreetRequest) -> JSONResponse:
    try:
        message = payload.message.strip()
        if not message:
            return structured_error(400, "message must not be blank", tool="greet_tool2")
        reply = run_greet_tool2(message)
        return JSONResponse(
            content={
                "tool": "greet_tool2",
                "used_tool": reply is not None,
                "reply": reply,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return structured_error(500, str(exc), tool="greet_tool2")


@app.get("/capabilities")
def capabilities() -> dict[str, Any]:
    return {
        "server": "Harshwal Consulting Tool Server",
        "protocol": "mcp-style-discovery-over-http",
        "note": (
            "This endpoint exposes tool discoverability and JSON schema in an MCP-style format. "
            "It is not a full MCP transport implementation by itself."
        ),
        "tools": [
            {
                "name": "search_documents",
                "path": "/search_documents",
                "method": "POST",
                "description": "FAISS-based vector search over local .txt documents.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                    },
                    "required": ["query"],
                },
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string"},
                        "results": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": {"type": "string"},
                                    "file": {"type": "string"},
                                    "score": {"type": "number"},
                                },
                                "required": ["content", "file", "score"],
                            },
                        },
                        "count": {"type": "integer"},
                        "error": {"type": "string"},
                    },
                },
                "example_request": {"query": "VPN and MFA", "top_k": 3},
                "example_response": {
                    "tool": "search_documents",
                    "results": [{"content": "...", "file": "remote_access.txt", "score": 0.91}],
                    "count": 1,
                },
            },
            {
                "name": "greet_tool2",
                "path": "/greet_tool2",
                "method": "POST",
                "description": "Returns a fixed greeting when the input message is a greeting.",
                "input_schema": {
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                },
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string"},
                        "used_tool": {"type": "boolean"},
                        "reply": {"type": ["string", "null"]},
                        "error": {"type": "string"},
                    },
                },
                "example_request": {"message": "hello there"},
                "example_response": {
                    "tool": "greet_tool2",
                    "used_tool": True,
                    "reply": "Hello from Harshwal Consultation",
                },
            },
            {
                "name": "summarize_doc",
                "path": "/summarize_doc",
                "method": "POST",
                "description": "Upload a .txt, .pdf, or .docx file and return a 200-word summary.",
                "input_schema": {
                    "type": "object",
                    "properties": {"file": {"type": "string", "format": "binary"}},
                    "required": ["file"],
                },
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "error": {"type": "string"},
                    },
                },
                "example_request": {"file": "policy.pdf"},
                "example_response": {"summary": "Concise 200-word summary..."},
            },
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("tool_server.app:app", host="127.0.0.1", port=8000, reload=True)
