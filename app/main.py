from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    BackgroundTasks,
    Request,
    File,
    Depends,
)
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from app.schemas import (
    SourceResponse,
    AgentChatRequest,
    AgentChatResponse,
)
from app.core.redis_client import r, cached_search
import asyncio, time, uuid, shutil
from pathlib import Path
from app.services.rag_service import RAGService
from app.services.index_tasks import rebuild_index_task
from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
    APIStatusError,
)
from app.db.models import User
from app.db.database import get_db
from sqlalchemy.orm import Session
from app.agent.runner import run_agent, AgentContext
from app.agent.session import save_session, load_session, trim_history
from app.services.memory_service import load_memories, save_memory
from app.core.logging_config import logger as app_logger
from app.core.request_context import get_request_id, request_id
from app.routers.auth import router as auth_router, get_current_user
from app.routers.documents import router as documents_router
from app.routers.rag import router as rag_router

import os
from dotenv import load_dotenv

load_dotenv()

index_dir = Path("indexes/20e988a3a5664a3ca8bd4d05e40e357c")

logger = app_logger.getChild("main")


@asynccontextmanager
async def lifespan(app: FastAPI):

    active_dir = r.get("rag:active_index_dir")
    if active_dir:
        active_dir = active_dir.replace("\\", "/")

    app.state.rag_service = RAGService(
        index_dir=Path(active_dir) if active_dir else index_dir
    )

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL")
    model = os.getenv("DEEPSEEK_MODEL") or "deepseek-flash"
    # 初始化 OpenAI Client
    # 如果 API Key 不存在，抛出 ValueError
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY in .env")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url or "https://api.deepseek.com",
        timeout=30.0,
        max_retries=2,
    )

    app.state.llm_client = client
    app.state.llm_model = model
    app.state.rag_semaphore = asyncio.Semaphore(3)
    yield

    app.state.llm_client.close()
    app.state.llm_client = None
    app.state.llm_model = None
    app.state.rag_service = None


app = FastAPI(lifespan=lifespan)
app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(rag_router)


@app.get("/health")
def health():
    return {"status": "ok"}


def blocking_work():
    time.sleep(2)
    return {"message": "done"}


@app.get("/delay/offload")
async def delay_offload():
    return await asyncio.to_thread(blocking_work)


@app.get("/delay/blocking")
async def delay():
    time.sleep(2)
    return {"message": "done"}


@app.get("/delay/thread")
def delay():
    time.sleep(2)
    return {"message": "done"}


@app.get("/delay")
async def delay():
    await asyncio.sleep(2)
    return {"message": "done"}


def process_document(doc_id: int):

    r.set(f"task:{doc_id}:status", "RUNNING", ex=3600)
    print(f"doc[{doc_id}] starts processing")
    time.sleep(3)
    print(f"doc[{doc_id}] ends processing")
    r.set(f"task:{doc_id}:status", "SUCCESS", ex=3600)


@app.post("/documents/process", status_code=202)
def start_processing(doc_id: int, background_tasks: BackgroundTasks):

    background_tasks.add_task(process_document, doc_id)
    r.set(f"task:{doc_id}:status", "PENDING", ex=3600)
    return {"message": "Task accepted", "doc_id": doc_id}


@app.get("/tasks/{doc_id}")
def get_task_status(doc_id: int):
    status = r.get(f"task:{doc_id}:status")
    if status is None:
        raise HTTPException(404, detail="Document not found")
    return {"doc_id": doc_id, "status": status}


@app.post("/documents/upload", status_code=202)
def upload_document(
    background_tasks: BackgroundTasks, request: Request, file: UploadFile = File(...)
):
    source = Path(file.filename)
    if source.suffix.lower() != ".txt":
        raise HTTPException(400, detail="Only TXT files are allowed")

    max_size = 2 * 1024 * 1024
    if file.size is not None and file.size > max_size:
        raise HTTPException(413, detail="File too large")

    folder = Path("uploads")
    folder.mkdir(parents=True, exist_ok=True)

    saved_name = f"{uuid.uuid4().hex}{source.suffix}"
    destination = folder / saved_name
    with open(destination, "wb") as dst:
        shutil.copyfileobj(file.file, dst)

    task_id = uuid.uuid4().hex
    target_dir = Path("indexes") / task_id
    key = f"index_task:{task_id}:status"
    r.set(key, "PENDING", ex=3600)
    background_tasks.add_task(
        rebuild_index_task,
        task_id=task_id,
        source_dir=folder,
        target_dir=target_dir,
        rag_service=request.app.state.rag_service,
    )

    return {
        "filename": file.filename,
        "saved_as": saved_name,
        "task_id": task_id,
        "status": "PENDING",
    }


@app.get("/index-tasks/{task_id}")
def get_index_task_status(task_id: str):

    # 1. 根据 task_id 生成 Redis Key
    key = f"index_task:{task_id}:status"
    # 2. 从 Redis 查询状态
    status = r.get(key)

    # 3. 如果状态不存在，返回 HTTP 404
    if status is None:
        raise HTTPException(404, detail="Task not found")
    # 4. 返回 task_id 和 status
    return {"task_id": task_id, "status": status}


@app.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat(
    request: AgentChatRequest,
    http_request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    memories = load_memories(db, current_user.id)
    session_id = f"{current_user.id}:{request.session_id}"

    messages = load_session(session_id)
    messages.append({"role": "user", "content": request.question})
    messages = trim_history(messages, max_turns=5)
    # TODO 1：从 app.state 获取 rag_service
    rag_service = app.state.rag_service
    # TODO 2：创建 AgentContext
    context = AgentContext(
        rag_service=rag_service,
        user_id=current_user.id,
        allow_memory_write=request.question.startswith("请记住"),
    )
    # TODO 3：构造 messages
    # [{"role": "user", "content": request.question}]
    # TODO 4：调用 run_agent()
    # 传入 client、model、context、max_steps
    start = time.perf_counter()
    result = run_agent(
        messages=messages,
        client=http_request.app.state.llm_client,
        model=http_request.app.state.llm_model,
        context=context,
        max_steps=request.max_steps,
        max_total_tokens=request.max_total_tokens,
        user_memories=memories,
        rag_mode=request.rag_mode,
    )

    elapsed = time.perf_counter() - start
    messages = trim_history(messages, max_turns=5)
    save_session(session_id, messages)
    # TODO 5：返回 {"answer": answer}
    return {
        "answer": result.answer,
        "status": result.status,
        "steps": result.steps,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "tool_calls_count": result.tool_calls_count,
        "elapsed": elapsed,
        "traces": result.traces,
    }


@app.middleware("http")
async def get_elapsed(request, call_next):
    response = None
    status_code = None
    token = request_id.set(uuid.uuid4().hex)
    request.state.request_id = get_request_id()
    start = time.perf_counter()

    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = get_request_id()

    except Exception:
        logger.exception("Request failed")
        status_code = 500
        raise
    finally:
        method = request.method
        url_path = request.url.path
        if response is not None:
            status_code = response.status_code
        elapsed = time.perf_counter() - start
        logger.info(
            "Request Completed",
            extra={
                "method": method,
                "path": url_path,
                "status_code": status_code,
                "elapsed": elapsed,
            },
        )
        request_id.reset(token)
    return response


@app.exception_handler(APITimeoutError)
async def handle_timeout(request: Request, exc: APITimeoutError):

    logger.exception("LLM request timed out")

    return JSONResponse(status_code=504, content={"detail": "LLM request timed out"})


@app.exception_handler(APIConnectionError)
async def handle_connection(request: Request, exc: APIConnectionError):

    logger.exception("Unable to connect to the LLM provider.")

    return JSONResponse(
        status_code=502, content={"detail": "Unable to connect to the LLM provider."}
    )


@app.exception_handler(RateLimitError)
async def handle_ratelimit(request: Request, exc: RateLimitError):

    logger.exception("LLM provider rate limit exceeded. Please try again later.")

    return JSONResponse(
        status_code=503,
        content={"detail": "LLM provider rate limit exceeded. Please try again later."},
    )


@app.exception_handler(AuthenticationError)
async def handle_authentication(request: Request, exc: AuthenticationError):

    logger.exception(
        "LLM provider authentication failed. Please contact the administrator."
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "LLM provider authentication failed. Please contact the administrator."
        },
    )


@app.exception_handler(APIStatusError)
async def handle_status(request: Request, exc: APIStatusError):

    logger.exception("LLM provider returned an unsuccessful response.")

    return JSONResponse(
        status_code=502,
        content={"detail": "LLM provider returned an unsuccessful response."},
    )
