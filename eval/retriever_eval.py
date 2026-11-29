import json
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from eval.judge import Judge
from retriever import retrieve

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = BASE_DIR / "dataset" / "retrieval_golden.json"
THRESHOLD = 0.7
JUDGE_MODEL = Judge()


def load_goldens(path):
    with open(path, "r", encoding="utf-8") as f:
        goldens = json.load(f)

    return [
        g for g in goldens
        if not g.get("source", "").strip().upper().startswith("N/A")
    ]


def summarize_by_metric(result):
    summary = {}

    for test_result in result.test_results:
        for metric_data in test_result.metrics_data or []:
            if metric_data.score is not None:
                summary.setdefault(metric_data.name, []).append(metric_data.score)

    return {
        name: sum(scores) / len(scores)
        for name, scores in summary.items()
    }


def run():
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []

    for golden in goldens:
        docs = retrieve(golden["query"])["documents"]

        test_cases.append(
            LLMTestCase(
                input=golden["query"],
                actual_output="retrieval-only evaluation",
                expected_output=golden["ideal_answer"],
                retrieval_context=[doc.page_content for doc in docs],
            )
        )

    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "dense_mmr + bm25 + rrf + cross_encoder",
            "embedding_model": "embeddinggemma:latest",
            "final_k": 3,
            "judge_model": "GroqModel",
            "golden_set": GOLDEN_PATH.name,
        },
    )

    return summarize_by_metric(result)


def print_summary(name, summary):
    print(f"\n{name} evaluation")
    print("-" * 40)

    for metric, score in summary.items():
        print(f"{metric}: {score:.4f}")


if __name__ == "__main__":
    print_summary("retriever", run())