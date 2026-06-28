import json
import sys
from pathlib import Path

sys.path.append(".")

from src.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    HybridReranker,
)
from src.evaluator import RetrievalEvaluator
from src.statistical import StatisticalAnalyzer
from src.reporter import BenchmarkReporter


CORPUS_PATH = "/Users/prathamdharawat/play-ground/AI - May 2026/rag/4-f2-embedding-explorer/data/tickets/fintech_tickets_10k.json"
CORPUS_SIZE = 1000
TOP_K = 10


SEMANTIC_QUERIES = [
    ("payment failed insufficient funds", "payment_failure"),
    ("how to fix declined transaction", "payment_failure"),
    ("suspicious account activity detected", "fraud_alert"),
    ("identity verification not complete", "kyc_verification"),
    ("cannot log into account", "account_access"),
    ("get money back for failed payment", "refund_request"),
    ("credit score too low for loan", "loan_application"),
    ("auto debit not working", "nach_mandate"),
    ("upi transfer not going through", "upi_transaction"),
    ("unauthorized charge on card", "card_dispute"),
]


EXACT_QUERIES = [
    ("ERR_PAYMENT_4821", "payment_failure"),
    ("ERR_GATEWAY_503", "payment_failure"),
    ("ERR_INSUFFICIENT_FUNDS_3829", "payment_failure"),
    ("NACH_DISPUTE_PENDING", "nach_mandate"),
    ("ERR_CARD_DECLINED_441", "card_dispute"),
]


HYBRID_QUERIES = [
    ("ERR_PAYMENT_4821 transaction failed what should I do", "payment_failure"),
    ("ERR_INSUFFICIENT_FUNDS_3829 payment declined help", "payment_failure"),
    ("NACH mandate rejected how to fix", "nach_mandate"),
    ("ERR_CARD_DECLINED_441 card not working", "card_dispute"),
    ("ERR_GATEWAY_503 payment not processing", "payment_failure"),
]


QUERY_SETS = {
    "semantic": SEMANTIC_QUERIES,
    "exact": EXACT_QUERIES,
    "hybrid": HYBRID_QUERIES,
}


def load_corpus(path, limit):
    corpus_path = Path(path)

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}. "
            f"Update CORPUS_PATH in scripts/run_benchmark.py."
        )

    with open(corpus_path, "r", encoding="utf-8") as file:
        raw_tickets = json.load(file)

    if not isinstance(raw_tickets, list):
        raise ValueError("Expected corpus JSON to be a list of ticket dictionaries")

    selected_tickets = raw_tickets[:limit]
    normalized_tickets = []

    for index, ticket in enumerate(selected_tickets):
        ticket_id = ticket.get("id", index)
        category = ticket.get("category")

        text = (
            ticket.get("text")
            or ticket.get("message")
            or ticket.get("content")
            or ticket.get("description")
            or ticket.get("ticket_text")
        )

        if category is None:
            raise ValueError(f"Ticket at index {index} is missing required field: category")

        if text is None:
            raise ValueError(
                f"Ticket at index {index} is missing text field. "
                f"Expected one of: text, message, content, description, ticket_text"
            )

        normalized_tickets.append(
            {
                "id": ticket_id,
                "text": text,
                "category": category,
            }
        )

    return normalized_tickets


def get_relevant_ids(tickets, category):
    return {
        ticket["id"]
        for ticket in tickets
        if ticket["category"] == category
    }


def build_queries_and_relevant(tickets, query_specs):
    queries_and_relevant = []

    for query, category in query_specs:
        relevant_ids = get_relevant_ids(tickets, category)

        if not relevant_ids:
            raise ValueError(
                f"No relevant tickets found for category '{category}'. "
                f"Check category names in your corpus."
            )

        queries_and_relevant.append((query, relevant_ids))

    return queries_and_relevant


def build_documents(tickets):
    return [
        {
            "id": ticket["id"],
            "text": ticket["text"],
        }
        for ticket in tickets
    ]


def initialize_retrievers():
    return [
        BM25Retriever(),
        DenseRetriever(),
        HybridRetriever(),
        HybridReranker(),
    ]


def index_retrievers(retrievers, documents):
    for retriever in retrievers:
        print(f"Indexing {retriever.name()}...")

        retriever.index(documents)

        print(f"Finished indexing {retriever.name()}.")


def evaluate_query_sets(retrievers, evaluator, tickets):
    results_by_query_type = {}

    for query_type, query_specs in QUERY_SETS.items():
        print("\n" + "=" * 80)
        print(f"Evaluating query type: {query_type}")
        print("=" * 80)

        queries_and_relevant = build_queries_and_relevant(tickets, query_specs)
        batch_results_for_type = []

        for retriever in retrievers:
            print(f"Running {retriever.name()} on {query_type} queries...")

            batch_result = evaluator.evaluate_batch(
                queries_and_relevant=queries_and_relevant,
                retriever=retriever,
                k=TOP_K,
            )

            batch_results_for_type.append(batch_result)

            print(
                f"Finished {retriever.name()} | "
                f"Recall@{TOP_K}: {batch_result['avg_recall_at_k']:.4f} | "
                f"MRR: {batch_result['avg_mrr']:.4f}"
            )

        results_by_query_type[query_type] = batch_results_for_type

    return results_by_query_type


def get_metric(result, metric_name):
    if metric_name in result:
        return result[metric_name]

    if "metrics" in result and metric_name in result["metrics"]:
        return result["metrics"][metric_name]

    raise KeyError(
        f"Metric '{metric_name}' not found. "
        f"Available top-level keys: {list(result.keys())}"
    )


def build_overall_results(results_by_query_type):
    retriever_names = [
        batch_result["retriever"]
        for batch_result in next(iter(results_by_query_type.values()))
    ]

    overall_results = []

    for retriever_name in retriever_names:
        combined_per_query_results = []

        for batch_results_for_type in results_by_query_type.values():
            matching_result = next(
                result
                for result in batch_results_for_type
                if result["retriever"] == retriever_name
            )

            combined_per_query_results.extend(matching_result["per_query_results"])

        num_queries = len(combined_per_query_results)

        avg_recall = (
            sum(get_metric(result, "recall_at_k") for result in combined_per_query_results) / num_queries
            if num_queries
            else 0.0
        )

        avg_precision = (
            sum(get_metric(result, "precision_at_k") for result in combined_per_query_results) / num_queries
            if num_queries
            else 0.0
        )

        avg_mrr = (
            sum(get_metric(result, "mrr") for result in combined_per_query_results) / num_queries
            if num_queries
            else 0.0
        )

        avg_ndcg = (
            sum(get_metric(result, "ndcg_at_k") for result in combined_per_query_results) / num_queries
            if num_queries
            else 0.0
        )

        overall_results.append(
            {
                "retriever": retriever_name,
                "k": TOP_K,
                "num_queries": num_queries,
                "avg_recall_at_k": avg_recall,
                "avg_precision_at_k": avg_precision,
                "avg_mrr": avg_mrr,
                "avg_ndcg_at_k": avg_ndcg,
                "per_query_results": combined_per_query_results,
            }
        )

    return overall_results

def main():
    print("Loading corpus...")

    tickets = load_corpus(CORPUS_PATH, CORPUS_SIZE)

    documents = build_documents(tickets)

    print(f"Loaded {len(tickets)} tickets.")
    print(f"Using top_k={TOP_K}.")

    evaluator = RetrievalEvaluator()

    analyzer = StatisticalAnalyzer()

    reporter = BenchmarkReporter(output_dir="data/results")

    print("\nInitializing retrievers...")
    print("Note: HybridReranker is last because it loads a cross-encoder and is slower.")

    retrievers = initialize_retrievers()

    print("\nIndexing retrievers...")
    index_retrievers(retrievers, documents)

    print("\nRunning benchmark...")
    results_by_query_type = evaluate_query_sets(
        retrievers=retrievers,
        evaluator=evaluator,
        tickets=tickets,
    )

    print("\nBuilding overall results...")
    overall_results = build_overall_results(results_by_query_type)

    print("\nRunning statistical analysis...")
    statistical_results = analyzer.compare_all(
        batch_results_list=overall_results,
        metric="avg_recall_at_k",
    )

    print("\nGenerating report...")
    reporter.generate_full_report(
        all_batch_results=overall_results,
        statistical_results=statistical_results,
        results_by_query_type=results_by_query_type,
    )


if __name__ == "__main__":
    main()