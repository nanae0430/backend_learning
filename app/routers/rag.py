import json, asyncio, re
from fastapi import APIRouter, Request, HTTPException
from app.schemas import SearchResponse, AskResponse, AskRequest
from dataclasses import asdict
from app.core.redis_client import r
from app.core.rate_limit import check_rate_limit
from RAG.pipeline.citation import validate_citations

router = APIRouter(tags=["rag"])


@router.get("/search", response_model=SearchResponse)
def search(query: str, request: Request, top_k: int = 5):
    version = r.get("rag:index_version") or "0"
    key = f"search:{version}:{top_k}:{query}"
    value = r.get(key)
    if value is not None:
        return json.loads(value)
    results = request.app.state.rag_service.search(query, top_k)
    results = [
        {"chunk": asdict(chunk), "score": float(score)} for chunk, score in results
    ]
    response = {"query": query, "top_k": top_k, "results": results}
    r.set(key, json.dumps(response, ensure_ascii=False), ex=60)
    return response


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, http_request: Request):
    await asyncio.to_thread(
        check_rate_limit,
        client_id=(
            http_request.client.host if http_request.client is not None else "Unknown"
        ),
    )
    async with http_request.app.state.rag_semaphore:
        answer, results = await asyncio.to_thread(
            http_request.app.state.rag_service.answer,
            query=request.question,
            client=http_request.app.state.llm_client,
            model=http_request.app.state.llm_model,
            top_k=request.top_k,
            temperature=request.temperature,
            use_reranker=request.rerank,
        )

    citation_ids = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    citation_ids = set(citation_ids)
    validation = validate_citations(answer, results)
    if citation_ids and not validation:
        raise HTTPException(status_code=502, detail="invalid citation")
    sources = []
    for citation_id in sorted(citation_ids):
        if not 1 <= citation_id <= len(results):
            continue
        chunk, score = results[citation_id - 1]
        source = {
            "citation_id": citation_id,
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "text": chunk.text,
            "score": score,
        }
        sources.append(source)

    return {
        "answer": answer,
        "top_k": request.top_k,
        "rerank": request.rerank,
        "sources": sources,
    }
