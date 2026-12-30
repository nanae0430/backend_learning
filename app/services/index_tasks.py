from RAG.pipeline.index_builder import build_index
from app.core.redis_client import r
from app.services.rag_service import RAGService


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
