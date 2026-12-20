from fastapi import (
    FastAPI,
    HTTPException,
    Response,
    UploadFile,
    BackgroundTasks,
    Request,
    File,
    Depends,
)
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from database import get_db
from models import Document, User
from schemas import (
    DocumentResponse,
    AskResponse,
    AskRequest,
    DocumentCreate,
    DocumentUpdate,
    SearchResponse,
    SourceResponse,
    AgentChatRequest,
    AgentChatResponse,
    RegisterRequest,
    RegisterResponse,
    LoginRequest,
)
from redis_demo import r, cached_search
import asyncio, time, uuid, shutil, re, json
from pathlib import Path
from rag_service import RAGService
from dataclasses import asdict
from index_tasks import rebuild_index_task
from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
    APIStatusError,
)
from dotenv import dotenv_values
from RAG.pipeline.citation import validate_citations
from agent_demo import run_agent, AgentContext
from agent_session import save_session, load_session, trim_history
from logging_config import logger as app_logger
from request_context import get_request_id, request_id
from rate_limit import check_rate_limit
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()
index_dir = Path("indexes/20e988a3a5664a3ca8bd4d05e40e357c")

logger = app_logger.getChild("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_service = RAGService(index_dir=index_dir)
    # TODO 1: 使用 dotenv_values() 读取现有 .env
    # 注意：main.py 所在目录就是当前后端项目目录
    config = dotenv_values(Path(__file__).resolve().parent / ".env")
    # TODO 2: 获取 DEEPSEEK_API_KEY,DEEPSEEK_BASE_URL,DEEPSEEK_MODEL
    api_key = config.get("DEEPSEEK_API_KEY")
    base_url = config.get("DEEPSEEK_BASE_URL")
    model = config.get("DEEPSEEK_MODEL") or "deepseek-flash"
    # TODO 3: 初始化 OpenAI Client
    # 如果 API Key 不存在，抛出 ValueError
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY in .env")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url or "https://api.deepseek.com",
        timeout=30.0,
        max_retries=2,
    )
    # TODO 4: 保存到 app.state
    # app.state.llm_client = ...
    # app.state.llm_model = ...
    app.state.llm_client = client
    app.state.llm_model = model
    app.state.rag_semaphore = asyncio.Semaphore(3)
    yield

    app.state.llm_client.close()
    app.state.llm_client = None
    app.state.llm_model = None
    app.state.rag_service = None


app = FastAPI(lifespan=lifespan)

documents = {
    123: {"title": "Transformer"},
    456: {"title": "RAG"},
}


@app.get("/health")
def health():
    return {"status": "ok"}


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    token = credentials.credentials
    user_id = decode_access_token(token)
    user = db.get(User, user_id)

    if user is None:
        raise HTTPException(status_code=401, detail="Invalid user ID")

    return user


@app.get("/auth/me", response_model=RegisterResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user


@app.get("/search", response_model=SearchResponse)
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


@app.get("/documents/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    key = f"document:{doc_id}"
    value = r.get(key)
    if value is not None:
        cached = json.loads(value)
        if cached["user_id"] != current_user.id:
            raise HTTPException(404, detail="Document not found")
        return cached

    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )

    if document is not None:
        r.set(key, DocumentResponse.model_validate(document).model_dump_json(), ex=60)
        return document
    else:
        raise HTTPException(404, detail="Document not found")


@app.delete("/documents/{doc_id}", status_code=204, response_class=Response)
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    key = f"document:{doc_id}"
    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )
    if document is None:
        raise HTTPException(404, detail="Document not found")

    db.delete(document)
    db.commit()
    r.delete(key)

    return Response(status_code=204)


@app.post("/documents", response_model=DocumentResponse, status_code=201)
def add_document(
    request: DocumentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):

    document = Document(title=request.title, user_id=current_user.id)
    db.add(document)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Database constraint violation")
    db.refresh(document)
    return document


@app.patch("/documents/{doc_id}", response_model=DocumentResponse)
def update_document(
    doc_id: int,
    request: DocumentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )
    key = f"document:{doc_id}"

    if document is None:
        raise HTTPException(404, detail="Document not found")

    document.title = request.title
    db.commit()
    r.delete(key)
    db.refresh(document)
    return document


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


@app.post("/ask", response_model=AskResponse)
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


@app.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat(
    request: AgentChatRequest,
    http_request: Request,
):
    messages = load_session(request.session_id)
    messages.append({"role": "user", "content": request.question})
    messages = trim_history(messages, max_turns=5)
    # TODO 1：从 app.state 获取 rag_service
    rag_service = app.state.rag_service
    # TODO 2：创建 AgentContext
    context = AgentContext(rag_service=rag_service)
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
    )

    elapsed = time.perf_counter() - start
    messages = trim_history(messages, max_turns=5)
    save_session(request.session_id, messages)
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


@app.post(
    "/auth/register",
    response_model=RegisterResponse,
    status_code=201,
)
def register(
    request: RegisterRequest,
    db: Session = Depends(get_db),
):
    hashed_password = hash_password(request.password)
    user = User(username=request.username, password_hash=hashed_password)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="User already existed")
    db.refresh(user)
    return user


@app.post("/auth/login")
def login(
    request: LoginRequest,
    db: Session = Depends(get_db),
):
    user = db.scalar(select(User).where(User.username == request.username))
    if user is None or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Username or Password mistake")
    token = create_access_token(user.id)
    return {"access_token": token, "token_type": "bearer"}
