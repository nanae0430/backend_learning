from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    rerank: bool = False
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class PostRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=50)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    title: str = Field(min_length=1, max_length=200)


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class DocumentUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class ChunkResponse(BaseModel):
    chunk_id: str
    doc_id: str
    start_char: int
    end_char: int
    text: str


class SearchResult(BaseModel):
    chunk: ChunkResponse
    score: float


class SearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[SearchResult]


class SourceResponse(BaseModel):
    citation_id: int
    chunk_id: str
    doc_id: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    top_k: int
    rerank: bool
    sources: list[SourceResponse]


class AgentChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    max_steps: int = Field(default=5, ge=1, le=5)
    session_id: str = Field(min_length=1, max_length=64)
    max_total_tokens: int | None = Field(default=None, ge=1, strict=True)
    rag_mode: bool = False


class AgentChatResponse(BaseModel):
    answer: str
    status: Literal[
        "completed",
        "max_steps_exceeded",
        "token_budget_exceeded",
        "context_exceeded",
        "insufficient_evidence",
        "tool_budget_exceeded",
    ]
    steps: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tool_calls_count: int
    elapsed: float
    traces: list[dict]


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)


class RegisterResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)


if __name__ == "__main__":
    from app.schemas import SearchResponse

    data = {
        "query": "Transformer",
        "top_k": 1,
        "results": [
            {
                "chunk": {
                    "chunk_id": "chunk_001",
                    "doc_id": "doc_001",
                    "start_char": 0,
                    "end_char": 100,
                    "text": "Transformer uses self-attention.",
                },
                "score": 0.92,
            }
        ],
    }

    response = SearchResponse(**data)

    print(response.model_dump())
