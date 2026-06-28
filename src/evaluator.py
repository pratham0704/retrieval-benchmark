import math


class RetrievalEvaluator:
    def recall_at_k(self, relevant_ids, results, k):
        relevant_ids = set(relevant_ids)

        if not relevant_ids:
            return 0.0

        retrieved_ids = {result["id"] for result in results[:k]}

        return len(relevant_ids.intersection(retrieved_ids)) / len(relevant_ids)

    def precision_at_k(self, relevant_ids, results, k):
        relevant_ids = set(relevant_ids)

        if k <= 0:
            return 0.0

        retrieved_ids = {result["id"] for result in results[:k]}

        return len(relevant_ids.intersection(retrieved_ids)) / k

    def mrr(self, relevant_ids, results):
        relevant_ids = set(relevant_ids)

        for rank, result in enumerate(results, start=1):
            if result["id"] in relevant_ids:
                return 1 / rank

        return 0.0

    def ndcg_at_k(self, relevant_ids, results, k):
        relevant_ids = set(relevant_ids)

        if not relevant_ids or k <= 0:
            return 0.0

        dcg = 0.0

        for rank, result in enumerate(results[:k], start=1):
            if result["id"] in relevant_ids:
                dcg += 1 / math.log2(rank + 1)

        ideal_relevant_count = min(len(relevant_ids), k)

        idcg = 0.0

        for rank in range(1, ideal_relevant_count + 1):
            idcg += 1 / math.log2(rank + 1)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    def evaluate(self, relevant_ids, results, k=10):
        relevant_ids = set(relevant_ids)

        return {
            "recall_at_k": self.recall_at_k(relevant_ids, results, k),
            "precision_at_k": self.precision_at_k(relevant_ids, results, k),
            "mrr": self.mrr(relevant_ids, results),
            "ndcg_at_k": self.ndcg_at_k(relevant_ids, results, k),
            "k": k,
            "num_relevant": len(relevant_ids),
            "num_retrieved": len(results[:k]),
        }

    def evaluate_batch(self, queries_and_relevant, retriever, k=10):
        per_query_results = []

        for query, relevant_ids in queries_and_relevant:
            results = retriever.retrieve(query, top_k=k)

            metrics = self.evaluate(
                relevant_ids=relevant_ids,
                results=results,
                k=k,
            )

            per_query_results.append(
                {
                    "query": query,
                    "relevant_ids": set(relevant_ids),
                    "retrieved_results": results,
                    "metrics": metrics,
                }
            )

        num_queries = len(per_query_results)

        if num_queries == 0:
            return {
                "retriever": retriever.name(),
                "k": k,
                "num_queries": 0,
                "avg_recall_at_k": 0.0,
                "avg_precision_at_k": 0.0,
                "avg_mrr": 0.0,
                "avg_ndcg_at_k": 0.0,
                "per_query_results": [],
            }

        avg_recall = sum(
            item["metrics"]["recall_at_k"] for item in per_query_results
        ) / num_queries

        avg_precision = sum(
            item["metrics"]["precision_at_k"] for item in per_query_results
        ) / num_queries

        avg_mrr = sum(
            item["metrics"]["mrr"] for item in per_query_results
        ) / num_queries

        avg_ndcg = sum(
            item["metrics"]["ndcg_at_k"] for item in per_query_results
        ) / num_queries

        return {
            "retriever": retriever.name(),
            "k": k,
            "num_queries": num_queries,
            "avg_recall_at_k": avg_recall,
            "avg_precision_at_k": avg_precision,
            "avg_mrr": avg_mrr,
            "avg_ndcg_at_k": avg_ndcg,
            "per_query_results": per_query_results,
        }