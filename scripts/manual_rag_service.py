from app.services.rag_service import RAGService
from pathlib import Path
from dotenv import dotenv_values
from openai import OpenAI
from app.core.paths import PROJECT_ROOT

config = dotenv_values(PROJECT_ROOT / ".env")
api_key = config.get("DEEPSEEK_API_KEY")
base_url = config.get("DEEPSEEK_BASE_URL")
model = config.get("DEEPSEEK_MODEL")

if not api_key:
    raise ValueError("Missing DEEPSEEK_API_KEY in .env")

# 创建客户端
client = OpenAI(
    api_key=api_key,
    base_url=base_url or "https://api.deepseek.com",
)

if __name__ == "__main__":

    service = RAGService(r"C:\Users\527\Desktop\ZY\llm\RAG\index_smoke")

    print("Embedding shape:", service.index_snapshot[0].shape)
    print("Chunk count:", len(service.index_snapshot[1]))
    print("BM25 documents:", service.index_snapshot[2]["num_docs"])

    results = service.search(
        query="Who is Miku?",
        top_k=2,
    )

    for chunk, score in results:
        print(chunk.text, score)

    assert len(results) <= 2

    old_snapshot = service.index_snapshot
    try:
        service.reload_index("not_existing_dir")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")

    assert service.index_snapshot is old_snapshot

    service.reload_index("indexes/20e988a3a5664a3ca8bd4d05e40e357c")
    assert service.index_snapshot is not old_snapshot
    print("Embedding shape:", service.index_snapshot[0].shape)
    print("Chunk count:", len(service.index_snapshot[1]))
    print("BM25 documents:", service.index_snapshot[2]["num_docs"])
    results = service.search(
        query="新上传文档中的一个独特问题",
        top_k=4,
    )

    for chunk, score in results:
        print(chunk.text, score)

    prompt, results = service.prepare_answer(
        query="Who is Miku?",
        top_k=3,
    )

    print(prompt)

    answer, results = service.answer(
        query="Who is Miku?",
        client=client,
        model=model,
        top_k=3,
    )

    print(answer)
