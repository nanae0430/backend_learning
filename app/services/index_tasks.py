from RAG.pipeline.index_builder import build_index
from RAG.pipeline.chunker import chunk_document
from RAG.pipeline.embedding import encode_chunks
from RAG.pipeline.storage import (
    load_bm25_index,
    load_index,
    load_source_map,
    save_index,
    save_source_map,
)
from app.core.redis_client import r
from app.services.rag_service import RAGService
from RAG.pipeline.schema import Document
from sentence_transformers import SentenceTransformer
import torch


def rebuild_index_task(task_id, source_dir, target_dir, rag_service: RAGService):

    key = f"index_task:{task_id}:status"

    # TODO 1：设置 RUNNING 状态
    r.set(key, "RUNNING", ex=3600)
    try:
        # TODO 2：调用 build_index()
        # 参数：source_dir、target_dir、model
        build_index(source_dir, target_dir, rag_service.embedding_model)
        rag_service.reload_index(target_dir)
        # TODO 3：设置 SUCCESS 状态
        r.set("rag:active_index_dir", target_dir.as_posix())
        r.incr("rag:index_version")
        r.set(key, "SUCCESS", ex=3600)

    except Exception:
        # TODO 4：设置 FAILED 状态
        r.set(key, "FAILED", ex=3600)
        raise


def append_index(
    documents: list[Document],
    old_index_dir: str,
    target_dir: str,
    model: SentenceTransformer,
    chunk_size: int = 500,
    overlap: int = 100,
) -> None:
    # TODO 1: 加载已有 Embeddings 和 Chunks
    old_embeddings, old_chunks = load_index(old_index_dir)
    # TODO 2: 加载已有 source_map
    source_map = load_source_map(old_index_dir)
    # TODO 3: 过滤已经建立索引的 documents
    new_documents = [doc for doc in documents if doc.doc_id not in source_map]
    # TODO 4: 仅切分新增文档
    new_chunks = []
    for document in documents:
        new_chunks.extend(chunk_document(document, chunk_size, overlap))
        source_map[document.doc_id] = document.source
    # TODO 5: 仅计算新增 Chunk 的 Embeddings
    new_embeddings = encode_chunks(new_chunks, model)
    # TODO 6: 拼接新旧 Embeddings 和 Chunks
    embeddings = torch.cat(old_embeddings, new_embeddings)
    chunks = old_chunks.extend(new_chunks)
    # TODO 7: 更新 source_map

    # TODO 8: 保存新索引
    save_source_map(source_map, target_dir)
    save_index(embeddings, chunks, target_dir)
