from threading import Lock
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from RAG.pipeline.generator import generate_answer
from RAG.pipeline.storage import load_index, load_bm25_index
from RAG.pipeline.query_pipeline import retrieve
from RAG.pipeline.prompt_builder import build_prompt


class RAGService:

    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_update_lock = Lock()

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        self.reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        embeddings, chunks = load_index(index_dir)
        bm25_index = load_bm25_index(index_dir)

        self.index_snapshot = (embeddings, chunks, bm25_index)

    def search(self, query, top_k=5, retrieval_k=10, use_reranker=True):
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
            use_reranker=use_reranker,
        )

    def reload_index(self, new_index_dir):

        # TODO 1：加载新 Embeddings 和 Chunks
        embeddings, chunks = load_index(new_index_dir)
        # TODO 2：加载新 BM25 索引
        bm25_index = load_bm25_index(new_index_dir)
        # TODO 3：把三个新资源组成元组
        # 一次性赋值给 self.index_snapshot
        if embeddings.shape[0] != len(chunks) or len(chunks) != bm25_index["num_docs"]:
            raise ValueError("Index components mismatch")

        self.index_snapshot = embeddings, chunks, bm25_index
        self.index_dir = Path(new_index_dir)

    def prepare_answer(self, query: str, top_k: int = 5, use_reranker=True):
        # 1. 调用 self.search()
        # 得到 list[tuple[Chunk, float]]
        results = self.search(query, top_k, use_reranker=use_reranker)
        # 2. 调用 build_prompt()
        # 将 question 和检索结果组合成 Prompt
        prompt = build_prompt(query, results)
        # 3. 返回 prompt 和 results
        return prompt, results

    def answer(self, query, client, model, top_k=5, temperature=0.7, use_reranker=True):
        # 1. 调用 self.prepare_answer()
        # 获得 prompt 和 results
        prompt, results = self.prepare_answer(query, top_k, use_reranker=use_reranker)
        # 2. 调用 generate_answer()
        # 获得 LLM 返回的答案
        answer = generate_answer(prompt, client, model, temperature=temperature)
        # 3. 返回 answer 和 results
        return answer, results
