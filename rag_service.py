from sentence_transformers import SentenceTransformer, CrossEncoder

from RAG.pipeline.storage import load_index, load_bm25_index
from RAG.pipeline.query_pipeline import retrieve


class RAGService:

    def __init__(self, index_dir: str):

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        self.reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        embeddings, chunks = load_index(index_dir)
        bm25_index = load_bm25_index(index_dir)

        self.index_snapshot = (embeddings, chunks, bm25_index)

    def search(self, query, top_k=5, retrieval_k=10):
        embeddings, chunks, bm25_index = self.index_snapshot
        return retrieve(
            query=query,
            embeddings=embeddings,
            chunks=chunks,
            bm25_index=bm25_index,
            embedding_model=self.embedding_model,
            reranker_model=self.reranker_model,
            retrieval_k=retrieval_k,
            final_k=top_k,
        )

    def reload_index(self, new_index_dir):

        # TODO 1：加载新 Embeddings 和 Chunks
        embeddings, chunks = load_index(new_index_dir)
        # TODO 2：加载新 BM25 索引
        bm25_index = load_bm25_index(new_index_dir)
        # TODO 3：把三个新资源组成元组
        # 一次性赋值给 self.index_snapshot
        assert embeddings.shape[0] == len(chunks) == bm25_index["num_docs"]
        self.index_snapshot = embeddings, chunks, bm25_index
