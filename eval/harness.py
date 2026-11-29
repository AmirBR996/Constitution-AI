import json
import math


def load_goldens(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def summarize_by_metric(result):
    test_results = getattr(result, "test_results", None)

    if test_results is None:
        test_results = result if isinstance(result, list) else []

    buckets = {}

    for test_result in test_results:
        metrics = (
            getattr(test_result, "metrics_data", None)
            or getattr(test_result, "metrics", None)
            or []
        )

        for metric in metrics:
            name = getattr(metric, "name", "unknown")

            bucket = buckets.setdefault(
                name,
                {"scores": [], "passed": 0, "judged": 0, "errors": 0},
            )

            score = getattr(metric, "score", None)

            if getattr(metric, "error", None) or score is None:
                bucket["errors"] += 1
                continue

            bucket["judged"] += 1
            bucket["scores"].append(score)

            if getattr(metric, "success", False):
                bucket["passed"] += 1

    summary = {}

    for name, bucket in buckets.items():
        scores = bucket["scores"]
        judged = bucket["judged"]

        summary[name] = {
            "n": judged,
            "errors": bucket["errors"],
            "pass_rate": 100 * bucket["passed"] / judged if judged else float("nan"),
            "avg_score": sum(scores) / len(scores) if scores else float("nan"),
            "min_score": min(scores) if scores else float("nan"),
            "max_score": max(scores) if scores else float("nan"),
        }

    return summary


def _fmt(value, spec):
    return "nan" if math.isnan(value) else format(value, spec)


def print_summary(title, summary):
    print("\n" + "=" * 64)
    print(f"{title} (per-metric summary)")
    print("=" * 64)

    for name, data in summary.items():
        print(
            f"  {name:<26} "
            f"pass_rate={_fmt(data['pass_rate'], '5.0f')}%  "
            f"avg={_fmt(data['avg_score'], '.2f')}  "
            f"min={_fmt(data['min_score'], '.2f')}  "
            f"n={data['n']}  "
            f"errors={data['errors']}"
        )

    print("=" * 64)