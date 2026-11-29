from rag_service import RAGService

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

    service.reload_index("indexes/27c3656b5c184b14b8faa77d37289a5c")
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
