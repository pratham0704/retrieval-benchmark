# F4 — Retrieval Benchmark Engine

Rigorous evaluation of 4 retrieval configurations across 3 query types
with statistical significance testing.

## Retrieval Configurations

- BM25Retriever — sparse keyword retrieval
- DenseRetriever — semantic embedding retrieval
- HybridRetriever — BM25 + Dense + RRF
- HybridReranker — Hybrid + cross-encoder reranking

## Query Types

- Semantic — natural language queries
- Exact — error codes and identifiers
- Hybrid — mixed identifier + natural language

## Results

### Overall Performance (Recall@10)

[paste the table]

### Key Findings

1. Dense retrieval outperforms BM25 across all query types
   when relevance is defined by category membership

2. BM25 vs Dense is statistically significant (p=0.0013)
   Dense is genuinely better, not random variation

3. Dense vs HybridReranker is NOT significant (p=0.1329)
   Adding reranking doesn't help on this corpus at this scale

4. Definition of relevance determines which system wins
   Category-based relevance favors semantic retrieval
   Token-based relevance would favor BM25

5. Hybrid retrieval underperforms dense alone here
   RRF is diluted by BM25's poor category-level recall

## Statistical Significance

[paste the significance table]

## Corpus

- 1000 fintech support tickets
- 10 categories
- 20 total queries across 3 query types
