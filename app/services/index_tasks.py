from RAG.pipeline.index_builder import build_index, append_index
from RAG.pipeline.loader import load_documents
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


def append_index_task(task_id, source_dir, target_dir, rag_service: RAGService):
    key = f"index_task:{task_id}:status"

    # TODO 1：设置 RUNNING 状态
    try:
        with rag_service.index_update_lock:
            r.set(key, "RUNNING", ex=3600)
            append_index(
                documents=load_documents(source_dir),
                old_index_dir=rag_service.index_dir,
                target_dir=target_dir,
                model=rag_service.embedding_model,
            )
            rag_service.reload_index(target_dir)
            # TODO 3：设置 SUCCESS 状态
            r.set("rag:active_index_dir", target_dir.as_posix())
            r.incr("rag:index_version")
            r.set(key, "SUCCESS", ex=3600)

    except Exception:
        # TODO 4：设置 FAILED 状态
        r.set(key, "FAILED", ex=3600)
        raise
    # TODO 1: 获取索引更新锁

    # TODO 2: 设置 RUNNING 状态

    # TODO 3: 加载文档

    # TODO 4: 调用 append_index()

    # TODO 5: reload_index()

    # TODO 6: 更新 Redis 中的索引路径和版本

    # TODO 7: 设置任务状态，并处理异常
