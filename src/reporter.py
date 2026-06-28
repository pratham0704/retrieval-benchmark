import os
import json


class BenchmarkReporter:
    def __init__(self, output_dir="data/results"):
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir

    def print_summary_table(self, all_batch_results, k=10):
        print("\n=== RETRIEVAL BENCHMARK RESULTS ===")
        print(f"Metric: Recall@{k}, Precision@{k}, MRR, NDCG@{k}")
        print()

        print(
            f"{'Retriever':<24} "
            f"{f'Recall@{k}':>10} "
            f"{f'Precision@{k}':>14} "
            f"{'MRR':>8} "
            f"{f'NDCG@{k}':>10}"
        )

        print("─" * 72)

        for batch_result in all_batch_results:
            retriever_name = batch_result["retriever"]
            recall = batch_result["avg_recall_at_k"]
            precision = batch_result["avg_precision_at_k"]
            mrr = batch_result["avg_mrr"]
            ndcg = batch_result["avg_ndcg_at_k"]

            print(
                f"{retriever_name:<24} "
                f"{recall:>10.4f} "
                f"{precision:>14.4f} "
                f"{mrr:>8.4f} "
                f"{ndcg:>10.4f}"
            )

    def print_query_type_breakdown(self, results_by_query_type):
        print("\n=== QUERY TYPE BREAKDOWN ===")

        for query_type, batch_results_list in results_by_query_type.items():
            print(f"\nQuery Type: {query_type}")
            print("─" * 72)

            print(
                f"{'Retriever':<24} "
                f"{'Recall':>10} "
                f"{'Precision':>12} "
                f"{'MRR':>8} "
                f"{'NDCG':>10}"
            )

            print("─" * 72)

            best_retriever = None
            best_score = -1.0

            for batch_result in batch_results_list:
                retriever_name = batch_result["retriever"]
                recall = batch_result["avg_recall_at_k"]
                precision = batch_result["avg_precision_at_k"]
                mrr = batch_result["avg_mrr"]
                ndcg = batch_result["avg_ndcg_at_k"]

                if recall > best_score:
                    best_score = recall
                    best_retriever = retriever_name

                print(
                    f"{retriever_name:<24} "
                    f"{recall:>10.4f} "
                    f"{precision:>12.4f} "
                    f"{mrr:>8.4f} "
                    f"{ndcg:>10.4f}"
                )

            print(f"\nWinner on {query_type}: {best_retriever} with Recall={best_score:.4f}")

    def save_results(self, all_results, filename="benchmark_results.json"):
        output_path = os.path.join(self.output_dir, filename)

        serializable_results = self._make_json_serializable(all_results)

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(serializable_results, file, indent=2, ensure_ascii=False)

        return output_path

    def generate_full_report(self, all_batch_results, statistical_results, results_by_query_type):
        k = all_batch_results[0]["k"] if all_batch_results else 10

        self.print_summary_table(all_batch_results, k=k)

        if results_by_query_type:
            self.print_query_type_breakdown(results_by_query_type)

        if statistical_results:
            self._print_statistical_summary(statistical_results)

        all_results = {
            "batch_results": all_batch_results,
            "statistical_results": statistical_results,
            "results_by_query_type": results_by_query_type,
        }

        output_path = self.save_results(all_results)

        print(f"\nReport saved to: {output_path}")
        print("Benchmark report generation complete.")

    def _print_statistical_summary(self, statistical_results):
        print("\n=== STATISTICAL SIGNIFICANCE ===")

        metric = statistical_results.get("metric", "unknown")
        comparisons = statistical_results.get("comparisons", [])

        print(f"Metric: {metric}")
        print("─" * 95)

        print(
            f"{'Retriever A':<24} "
            f"{'Retriever B':<24} "
            f"{'Mean A':>8} "
            f"{'Mean B':>8} "
            f"{'p-value':>10} "
            f"{'Sig?':>8} "
            f"{'Winner':<20}"
        )

        print("─" * 95)

        for comparison in comparisons:
            significant_label = "yes" if comparison["significant"] else "no"

            print(
                f"{comparison['retriever_a']:<24} "
                f"{comparison['retriever_b']:<24} "
                f"{comparison['mean_a']:>8.4f} "
                f"{comparison['mean_b']:>8.4f} "
                f"{comparison['p_value']:>10.4f} "
                f"{significant_label:>8} "
                f"{comparison['winner']:<20}"
            )

    def _make_json_serializable(self, value):
        if isinstance(value, dict):
            return {
                key: self._make_json_serializable(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [
                self._make_json_serializable(item)
                for item in value
            ]

        if isinstance(value, tuple):
            return [
                self._make_json_serializable(item)
                for item in value
            ]

        if isinstance(value, set):
            return [
                self._make_json_serializable(item)
                for item in sorted(value)
            ]

        return value