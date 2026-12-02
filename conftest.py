import pytest
from fastapi.testclient import TestClient
from main import app
from database import Base, get_db, override_get_db, TestSessionLocal, test_engine
import models
from models import User
from sqlalchemy.orm import Session
import main
from RAG.pipeline.schema import Chunk


class FakeRAGService:
    def __init__(self, index_dir):
        self.index_dir = index_dir

    def search(self, query, top_k=5):
        return []

    def answer(self, query, client, model, temperature=0.7, use_reranker=True, top_k=5):
        if query == "test_ask_valid_citation":
            chunk = Chunk(
                chunk_id="chunk_001",
                doc_id="doc_001",
                start_char=0,
                end_char=32,
                text="Transformer uses self-attention.",
            )

            results = [(chunk, 0.95)]
            return "Transformer uses self-attention [1].", results

        elif query == "test_ask_invalid_citation":
            chunk = Chunk(
                chunk_id="chunk_001",
                doc_id="doc_001",
                start_char=0,
                end_char=32,
                text="Transformer uses self-attention.",
            )

            results = [(chunk, 0.95)]
            return "Transformer uses self-attention [2].", results

        elif query == "test_ask_no_citation":
            return "No relevant information found.", []

        else:
            raise ValueError("invalid test query.")


@pytest.fixture(scope="session")
def setup_test_db():

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    yield

    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def client(db_connection, monkeypatch):
    def override_get_db():
        with Session(
            bind=db_connection, join_transaction_mode="create_savepoint"
        ) as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(main, "RAGService", FakeRAGService)
    monkeypatch.setattr(
        main,
        "dotenv_values",
        lambda path: {
            "DEEPSEEK_API_KEY": "test-key",
            "DEEPSEEK_MODEL": "test-model",
        },
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def test_user(db_connection):
    with Session(bind=db_connection, join_transaction_mode="create_savepoint") as db:
        user = User(username="pytest_user")

        db.add(user)
        db.commit()
        db.refresh(user)

    return user.id


@pytest.fixture
def db_connection(setup_test_db):
    connection = test_engine.connect()
    transaction = connection.begin()
    try:
        yield connection
    finally:
        transaction.rollback()
        connection.close()
