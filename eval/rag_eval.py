import sys
import uuid
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)
from eval.judge import Judge
from rag_pipeline import RagPipeline
from eval.harness import load_goldens, summarize_by_metric, print_summary

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

load_dotenv()

GOLDEN_PATH = ROOT_DIR / "dataset" / "rag_golden.json"
JUDGE_MODEL = Judge()
THRESHOLD = 0.7
ATTEMPTS = 3


def ask(rag, query):
    answer_parts = []
    contexts = []

    for event in rag.chat_stream(
        message=query,
        user_id="eval",
        thread_id=f"eval_{uuid.uuid4().hex}",
    ):
        kind = event.get("type")

        if kind == "sources":
            contexts = [doc["page_content"] for doc in event.get("documents", [])]
        elif kind == "token":
            answer_parts.append(event.get("content", ""))

    return "".join(answer_parts).strip(), contexts


def ask_with_retry(rag, query):
    for _ in range(ATTEMPTS):
        try:
            answer, contexts = ask(rag, query)
        except Exception:
            continue

        if answer and contexts:
            return answer, contexts

    return None, []


def build_test_cases(rag, goldens):
    test_cases = []
    failed = []

    for golden in goldens:
        answer, contexts = ask_with_retry(rag, golden["query"])

        if answer is None:
            failed.append(golden["id"])
            continue

        test_cases.append(
            LLMTestCase(
                input=golden["query"],
                actual_output=answer,
                retrieval_context=contexts,
            )
        )

    return test_cases, failed


def run(rag):
    goldens = [
        g for g in load_goldens(GOLDEN_PATH)
        if not g.get("source", "").strip().upper().startswith("N/A")
    ]

    test_cases, failed = build_test_cases(rag, goldens)

    print(f"Answered: {len(test_cases)}/{len(goldens)}")
    if failed:
        print("No answer produced for:", failed)

    if not test_cases:
        return {}

    metrics = [
        ContextualRelevancyMetric(
            threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False
        ),
        FaithfulnessMetric(
            threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False
        ),
    ]

    evaluation = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
    )

    return summarize_by_metric(evaluation)


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())