from rag_service import RAGService

if __name__ == "__main__":

    service = RAGService(r"C:\Users\527\Desktop\ZY\llm\RAG\index_smoke")

    print("Embedding shape:", service.embeddings.shape)
    print("Chunk count:", len(service.chunks))
    print("BM25 documents:", service.bm25_index["num_docs"])

    results = service.search(
        query="Who is Miku?",
        top_k=2,
    )

    for chunk, score in results:
        print(chunk.text, score)

    assert len(results) <= 2
