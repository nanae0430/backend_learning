from rag_service import RAGService

service = RAGService(r"C:\Users\527\Desktop\ZY\llm\RAG\index_smoke")

print("Embedding shape:", service.embeddings.shape)
print("Chunk count:", len(service.chunks))
print("BM25 documents:", service.bm25_index["num_docs"])
