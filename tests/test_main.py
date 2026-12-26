import app.main as main, httpx, pytest, logging, asyncio, json, time
from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
    APIStatusError,
)
from logging.handlers import TimedRotatingFileHandler
from app.core.logging_config import JsonFormatter
from fastapi import HTTPException
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import app.routers.rag as rag_router_module


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search(client):

    response = client.get("/search", params={"query": "Transformer", "top_k": 5})
    assert response.status_code == 200
    assert response.json()["query"] == "Transformer"
    assert response.json()["top_k"] == 5
    assert response.json()["results"] == []


def test_get_document(client):
    response = client.get("/documents/abc")

    assert response.status_code == 422


def test_ask_no_citation(client):

    response = client.post(
        "/ask",
        json={
            "question": "test_ask_no_citation",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "No relevant information found."
    assert response.json()["top_k"] == 3
    assert response.json()["rerank"] == False
    assert response.json()["sources"] == []


def test_ask_valid_citation(client):

    response = client.post(
        "/ask",
        json={
            "question": "test_ask_valid_citation",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Transformer uses self-attention [1]."
    assert response.json()["top_k"] == 3
    assert response.json()["rerank"] == False
    assert response.json()["sources"][0]["citation_id"] == 1
    assert len(response.json()["sources"]) == 1
    assert response.json()["sources"][0]["chunk_id"] == "chunk_001"
    assert response.json()["sources"][0]["score"] == 0.95


def test_ask_invalid_citation(client):

    response = client.post(
        "/ask",
        json={
            "question": "test_ask_invalid_citation",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "invalid citation"


def test_ask_timeout(client, monkeypatch):
    def fake_answer(query, client, model, temperature=0.7, use_reranker=True, top_k=5):
        raise APITimeoutError(
            request=httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        )

    monkeypatch.setattr(
        client.app.state.rag_service,
        "answer",
        fake_answer,
    )

    response = client.post(
        "/ask",
        json={
            "question": "test_ask_timeout",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 504
    assert response.json()["detail"] == "LLM request timed out"


def test_ask_connection_error(client, monkeypatch):
    def fake_answer(query, client, model, temperature=0.7, use_reranker=True, top_k=5):
        raise APIConnectionError(
            request=httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        )

    monkeypatch.setattr(
        client.app.state.rag_service,
        "answer",
        fake_answer,
    )

    response = client.post(
        "/ask",
        json={
            "question": "test_ask_connection_error",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Unable to connect to the LLM provider."


@pytest.mark.parametrize(
    "question,top_k,temperature",
    [
        ["", 3, 0.7],
        ["1" * 501, 3, 0.7],
        ["test_ask_no_citation", 0, 0.7],
        ["test_ask_no_citation", 11, 0.7],
        ["test_ask_no_citation", 3, 2.7],
    ],
)
def test_ask_invalid_params(client, question, top_k, temperature):

    response = client.post(
        "/ask",
        json={
            "question": question,
            "top_k": top_k,
            "rerank": False,
            "temperature": temperature,
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error_type,status_code,detail",
    [
        [APITimeoutError, 504, "LLM request timed out"],
        [APIConnectionError, 502, "Unable to connect to the LLM provider."],
        [
            RateLimitError,
            503,
            "LLM provider rate limit exceeded. Please try again later.",
        ],
        [
            AuthenticationError,
            500,
            "LLM provider authentication failed. Please contact the administrator.",
        ],
        [
            APIStatusError,
            502,
            "LLM provider returned an unsuccessful response.",
        ],
    ],
)
def test_agent_chat_error(monkeypatch, client, error_type, status_code, detail):
    def make_openai_error(error_type):
        request = httpx.Request(
            "POST",
            "https://api.deepseek.com/chat/completions",
        )

        if issubclass(error_type, APIStatusError):
            upstream_status = {
                RateLimitError: 429,
                AuthenticationError: 401,
                APIStatusError: 500,
            }[error_type]

            response = httpx.Response(
                status_code=upstream_status,
                request=request,
            )

            return error_type(
                "Mock API error",
                response=response,
                body=None,
            )

        return error_type(request=request)

    def fake_run_agent(*args, **kwargs):
        raise make_openai_error(error_type)

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "load_session", lambda session_id: [])
    response = client.post(
        "/agent/chat",
        json={"question": "Hello", "session_id": "test-session"},
    )

    assert response.status_code == status_code
    assert response.json()["detail"] == detail


def test_logging(tmp_path):

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    handler = TimedRotatingFileHandler(
        filename=tmp_path / "app.log",
        when="S",
        interval=1,
        backupCount=3,
        encoding="utf-8",
    )

    logger = logging.getLogger(__name__)
    old_level = logger.level
    old_propagate = logger.propagate

    logger.setLevel(logging.INFO)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    try:
        logger.info("Before rollover")
        handler.doRollover()
        logger.info("After rollover")
        log_file = tmp_path / "app.log"
        backup_files = list(tmp_path.glob("app.log.*"))
        assert len(backup_files) == 1
        with open(backup_files[0], "r", encoding="utf-8") as f:
            content = f.read()

        assert "Before rollover" in content
        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()

        assert "After rollover" in content

    finally:

        logger.setLevel(old_level)
        logger.propagate = old_propagate
        logger.removeHandler(handler)
        handler.close()


def test_logger(caplog):
    logger = logging.getLogger("test_logger")

    with caplog.at_level("WARNING"):
        logger.debug("test_debug")
        logger.info("test_info")
        logger.warning("test_warning")
        logger.error("test_error")

    assert len(caplog.records) == 2
    assert caplog.records[0].levelname == "WARNING"
    assert caplog.records[0].getMessage() == "test_warning"
    assert caplog.records[0].name == "test_logger"
    assert caplog.records[1].levelname == "ERROR"
    assert caplog.records[1].getMessage() == "test_error"
    assert caplog.records[1].name == "test_logger"


def test_request_id(client):
    response1 = client.get("/health")
    response2 = client.get("/health")

    assert "X-Request-ID" in response1.headers
    assert "X-Request-ID" in response2.headers
    assert response1.headers["X-Request-ID"] is not None
    assert response2.headers["X-Request-ID"] is not None
    assert response1.headers["X-Request-ID"] != response2.headers["X-Request-ID"]
    for request_id in (
        response1.headers["X-Request-ID"],
        response2.headers["X-Request-ID"],
    ):
        assert len(request_id) == 32

        assert all(char in "0123456789abcdef" for char in request_id)


def test_request_id_log(client, caplog):
    try:
        with caplog.at_level("INFO"):
            response = client.get("/health")
        request_records = [
            record
            for record in caplog.records
            if record.name == "app.main" and getattr(record, "path", None) == "/health"
        ]

        assert len(request_records) == 1
        assert request_records[0].request_id == response.headers["X-Request-ID"]
    finally:
        pass


def test_request_id_concurrency(client, caplog):

    async def send_requests():
        transport = httpx.ASGITransport(app=client.app)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:

            responses = await asyncio.gather(
                async_client.get("/delay"),
                async_client.get("/delay"),
            )

            return responses

    with caplog.at_level("INFO"):
        responses = asyncio.run(send_requests())
    request_records = [
        record
        for record in caplog.records
        if record.name == "app.main" and getattr(record, "path", None) == "/delay"
    ]
    # 下面写你的断言
    request_ids = [response.headers.get("X-Request-ID") for response in responses]

    log_ids = [record.request_id for record in request_records]

    assert all(request_ids)
    assert len(set(request_ids)) == 2

    assert len(set(log_ids)) == 2
    assert set(log_ids) == set(request_ids)

    assert all(response.status_code == 200 for response in responses)


def test_log_exception(caplog):

    logger = logging.getLogger("test_logger")
    with caplog.at_level("INFO"):
        try:
            1 / 0
        except ZeroDivisionError:
            logger.exception("Tool execution failed")
    record = next(r for r in caplog.records if r.name == "test_logger")

    formatter = JsonFormatter()
    log = json.loads(formatter.format(record))

    assert log["message"] == "Tool execution failed"
    assert "ZeroDivisionError" in log["exception"]


def test_json_file(tmp_path):
    formatter = JsonFormatter()
    handler = logging.FileHandler(
        filename=tmp_path / "app.log",
        encoding="utf-8",
    )

    logger = logging.getLogger(__name__)
    old_level = logger.level
    old_propagate = logger.propagate

    logger.setLevel(logging.INFO)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    try:
        logger.info("This is a test log.")
        handler.flush()
        log_file = tmp_path / "app.log"
        with open(log_file, "r", encoding="utf-8") as f:
            log = json.load(f)
        assert log["level"] == "INFO"
        assert log["message"] == "This is a test log."
        assert log["logger"] == __name__
        assert log["request_id"] == "-"

    finally:

        logger.setLevel(old_level)
        logger.propagate = old_propagate
        logger.removeHandler(handler)
        handler.close()


def test_request_log_fields(client, caplog):
    try:
        with caplog.at_level("INFO"):
            response = client.get("/health")
        request_records = [
            record
            for record in caplog.records
            if record.name == "app.main" and getattr(record, "path", None) == "/health"
        ]

        assert len(request_records) == 1
        record = request_records[0]
        assert record.method == "GET"
        assert record.path == "/health"
        assert record.status_code == 200
        assert record.elapsed >= 0
        assert record.request_id == response.headers["X-Request-ID"]
    finally:
        pass


def test_global_timeout_handler(client):
    def test_timeout_endpoint():
        raise APITimeoutError(
            request=httpx.Request("GET", "http://testserver/test-timeout")
        )

    original_routes = list(client.app.router.routes)
    try:

        client.app.add_api_route(
            "/test-timeout", test_timeout_endpoint, methods=["GET"]
        )
        response = client.get("/test-timeout")

        assert response.status_code == 504
        assert response.json()["detail"] == "LLM request timed out"
    finally:
        client.app.router.routes = original_routes


def test_ask_rate_limit(client, monkeypatch):
    def fake_check_rate_limit(client_id):
        raise HTTPException(
            status_code=429,
            detail="Too many requests",
        )

    monkeypatch.setattr(
        rag_router_module,
        "check_rate_limit",
        fake_check_rate_limit,
    )
    client.app.state.rag_service = Mock()
    response = client.post(
        "/ask",
        json={
            "question": "test_ask_rate_limit",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )
    assert response.status_code == 429
    assert response.json()["detail"] == "Too many requests"
    client.app.state.rag_service.answer.assert_not_called()


def test_ask_semaphore(client, monkeypatch):
    active = 0
    max_active = 0
    lock = Lock()

    def fake_answer(**kwargs):
        nonlocal active, max_active

        with lock:
            active += 1
            max_active = max(max_active, active)

        try:
            time.sleep(0.2)
            return "No relevant information found.", []
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(
        rag_router_module,
        "check_rate_limit",
        lambda **kwargs: None,
    )

    monkeypatch.setattr(
        client.app.state.rag_service,
        "answer",
        fake_answer,
    )

    payload = {"question": "test semaphore"}

    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(
            pool.map(
                lambda _: client.post("/ask", json=payload),
                range(6),
            )
        )

    assert all(r.status_code == 200 for r in responses)
    assert max_active == 3
