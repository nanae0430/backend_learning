from sentence_transformers import SentenceTransformer, CrossEncoder

from RAG.pipeline.storage import load_index, load_bm25_index
from RAG.pipeline.query_pipeline import retrieve


class RAGService:

    def __init__(self, index_dir: str):

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        self.reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        self.embeddings, self.chunks = load_index(index_dir)

        self.bm25_index = load_bm25_index(index_dir)
