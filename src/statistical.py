from scipy import stats
import numpy as np


class StatisticalAnalyzer:
    def __init__(self):
        pass

    def paired_t_test(self, scores_a, scores_b, alpha=0.05):
        scores_a = list(scores_a)
        scores_b = list(scores_b)

        if len(scores_a) != len(scores_b):
            raise ValueError("scores_a and scores_b must have the same length")

        if len(scores_a) < 2:
            return {
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "alpha": alpha,
                "interpretation": "no significant difference",
            }

        statistic, p_value = stats.ttest_rel(scores_a, scores_b)

        if np.isnan(statistic):
            statistic = 0.0

        if np.isnan(p_value):
            p_value = 1.0

        mean_a = float(np.mean(scores_a))
        mean_b = float(np.mean(scores_b))

        significant = bool(p_value < alpha)

        if not significant:
            interpretation = "no significant difference"
        elif mean_a > mean_b:
            interpretation = "A is significantly better"
        elif mean_a < mean_b:
            interpretation = "A is significantly worse"
        else:
            interpretation = "no significant difference"

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant": significant,
            "alpha": alpha,
            "interpretation": interpretation,
        }

    def _normalize_metric_name(self, metric):
        if metric.startswith("avg_"):
            return metric.replace("avg_", "", 1)

        return metric

    def _extract_scores(self, batch_results, metric):
        metric = self._normalize_metric_name(metric)

        scores = []

        for item in batch_results["per_query_results"]:
            if "metrics" in item:
                scores.append(item["metrics"][metric])
            else:
                scores.append(item[metric])

        return scores

    def compare_all(self, batch_results_list, metric="avg_recall_at_k"):
        per_query_metric = self._normalize_metric_name(metric)

        comparisons = []

        for i in range(len(batch_results_list)):
            for j in range(i + 1, len(batch_results_list)):
                results_a = batch_results_list[i]
                results_b = batch_results_list[j]

                retriever_a = results_a["retriever"]
                retriever_b = results_b["retriever"]

                scores_a = self._extract_scores(results_a, per_query_metric)
                scores_b = self._extract_scores(results_b, per_query_metric)

                test_result = self.paired_t_test(scores_a, scores_b)

                mean_a = float(np.mean(scores_a)) if scores_a else 0.0
                mean_b = float(np.mean(scores_b)) if scores_b else 0.0

                if not test_result["significant"]:
                    winner = "tie"
                elif mean_a > mean_b:
                    winner = retriever_a
                elif mean_b > mean_a:
                    winner = retriever_b
                else:
                    winner = "tie"

                comparisons.append(
                    {
                        "retriever_a": retriever_a,
                        "retriever_b": retriever_b,
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "p_value": test_result["p_value"],
                        "significant": test_result["significant"],
                        "winner": winner,
                    }
                )

        return {
            "metric": per_query_metric,
            "comparisons": comparisons,
        }

    def summary(self, compare_results):
        metric = compare_results["metric"]
        comparisons = compare_results["comparisons"]

        print(f"\nStatistical Significance Summary")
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