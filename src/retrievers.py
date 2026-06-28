from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np


class BaseRetriever:
    def index(self, documents):
        raise NotImplementedError

    def retrieve(self, query, top_k=10):
        raise NotImplementedError

    def name(self):
        raise NotImplementedError


def _tokenize(text):
    return text.lower().split()


def _cosine_similarity(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(dot_product / (norm_a * norm_b))


def _rank_results(results, top_k):
    results.sort(key=lambda item: item["score"], reverse=True)

    ranked = []

    for rank, result in enumerate(results[:top_k], start=1):
        ranked.append(
            {
                "id": result["id"],
                "text": result["text"],
                "score": float(result["score"]),
                "rank": rank,
            }
        )

    return ranked


class BM25Retriever(BaseRetriever):
    def __init__(self):
        self.documents = []
        self.tokenized_documents = []
        self.bm25 = None

    def index(self, documents):
        self.documents = documents
        self.tokenized_documents = [_tokenize(document["text"]) for document in documents]
        self.bm25 = BM25Okapi(self.tokenized_documents)

    def retrieve(self, query, top_k=10):
        if not self.documents:
            return []

        if self.bm25 is None:
            raise ValueError("BM25Retriever has not been indexed yet")

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        results = []

        for document_position, score in enumerate(scores):
            document = self.documents[document_position]

            results.append(
                {
                    "id": document["id"],
                    "text": document["text"],
                    "score": float(score),
                }
            )

        return _rank_results(results, top_k)

    def name(self):
        return "BM25Retriever"


class DenseRetriever(BaseRetriever):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.document_embeddings = None

    def index(self, documents):
        self.documents = documents
        texts = [document["text"] for document in documents]

        if not texts:
            self.document_embeddings = np.array([])
            return

        self.document_embeddings = self.model.encode(texts)

    def retrieve(self, query, top_k=10):
        if not self.documents:
            return []

        if self.document_embeddings is None:
            raise ValueError("DenseRetriever has not been indexed yet")

        query_embedding = self.model.encode(query)
        results = []

        for document_position, document_embedding in enumerate(self.document_embeddings):
            document = self.documents[document_position]
            score = _cosine_similarity(query_embedding, document_embedding)

            results.append(
                {
                    "id": document["id"],
                    "text": document["text"],
                    "score": score,
                }
            )

        return _rank_results(results, top_k)

    def name(self):
        return "DenseRetriever"


class HybridRetriever(BaseRetriever):
    def __init__(self, rrf_k=60):
        self.rrf_k = rrf_k
        self.bm25_retriever = BM25Retriever()
        self.dense_retriever = DenseRetriever()
        self.documents = []
        self.documents_by_id = {}

    def index(self, documents):
        self.documents = documents
        self.documents_by_id = {document["id"]: document for document in documents}
        self.bm25_retriever.index(documents)
        self.dense_retriever.index(documents)

    def retrieve(self, query, top_k=10):
        if not self.documents:
            return []

        candidate_k = top_k * 2

        bm25_results = self.bm25_retriever.retrieve(query, top_k=candidate_k)
        dense_results = self.dense_retriever.retrieve(query, top_k=candidate_k)

        fused_results = self._rrf(
            bm25_results=bm25_results,
            dense_results=dense_results,
            k=self.rrf_k,
        )

        return fused_results[:top_k]

    def _rrf(self, bm25_results, dense_results, k=60):
        scores_by_id = {}

        for result in bm25_results:
            document_id = result["id"]
            rank = result["rank"]

            if document_id not in scores_by_id:
                scores_by_id[document_id] = 0.0

            scores_by_id[document_id] += 1 / (k + rank)

        for result in dense_results:
            document_id = result["id"]
            rank = result["rank"]

            if document_id not in scores_by_id:
                scores_by_id[document_id] = 0.0

            scores_by_id[document_id] += 1 / (k + rank)

        fused = []

        for document_id, score in scores_by_id.items():
            document = self.documents_by_id[document_id]

            fused.append(
                {
                    "id": document_id,
                    "text": document["text"],
                    "score": float(score),
                }
            )

        return _rank_results(fused, top_k=len(fused))

    def name(self):
        return "HybridRetriever"


class HybridReranker(BaseRetriever):
    def __init__(
        self,
        cross_encoder_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.cross_encoder_name = cross_encoder_name
        self.hybrid_retriever = HybridRetriever()
        self.cross_encoder = CrossEncoder(cross_encoder_name)
        self.documents = []

    def index(self, documents):
        self.documents = documents
        self.hybrid_retriever.index(documents)

    def retrieve(self, query, top_k=10):
        if not self.documents:
            return []

        candidate_k = top_k * 3
        candidates = self.hybrid_retriever.retrieve(query, top_k=candidate_k)

        if not candidates:
            return []

        pairs = []

        for candidate in candidates:
            pairs.append((query, candidate["text"]))

        rerank_scores = self.cross_encoder.predict(pairs)

        reranked_results = []

        for candidate, score in zip(candidates, rerank_scores):
            reranked_results.append(
                {
                    "id": candidate["id"],
                    "text": candidate["text"],
                    "score": float(score),
                }
            )

        return _rank_results(reranked_results, top_k)

    def name(self):
        return "HybridReranker"