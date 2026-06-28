# test_quick.py
import sys
sys.path.append('.')

from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

documents = [
    {"id": 0, "text": "Payment failed due to insufficient funds"},
    {"id": 1, "text": "ERR_PAYMENT_4821 transaction declined by bank"},
    {"id": 2, "text": "How to reset password and recover account"},
    {"id": 3, "text": "KYC verification failed missing PAN document"},
    {"id": 4, "text": "NACH mandate rejection due to account dormancy"},
    {"id": 5, "text": "Enterprise refund processed within 24 hours"},
]

query = "payment failed"

for RetrieverClass in [BM25Retriever, DenseRetriever, HybridRetriever]:
    retriever = RetrieverClass()
    retriever.index(documents)
    results = retriever.retrieve(query, top_k=3)
    print(f"\n{retriever.name()}:")
    for r in results:
        print(f"  [{r['rank']}] {r['score']:.4f} | {r['text']}")