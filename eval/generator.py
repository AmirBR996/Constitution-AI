import json
import warnings
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from eval.judge import Judge
from eval.harness import load_goldens, summarize_by_metric, print_summary
from generator import generate

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = BASE_DIR / "dataset" / "faithfullness_dataset.json"
ANSWERS_PATH = BASE_DIR / "dataset" / "generated_answers.json"
THRESHOLD = 0.7
ATTEMPTS = 3

model = Judge()


def as_list(context):
    if isinstance(context, str):
        return [context]
    return list(context)


def load_cache():
    if ANSWERS_PATH.exists():
        return json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache):
    ANSWERS_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def generate_answer(query, context_chunks):
    context_text = "\n\n".join(context_chunks)

    for _ in range(ATTEMPTS):
        try:
            answer = generate(query, context_text)
        except Exception:
            continue

        if answer and answer.strip():
            return answer

    return None


def build_test_cases(goldens):
    cache = load_cache()
    test_cases = []
    failed = []

    for g in goldens:
        key = g.get("id", g["query"])
        context = as_list(g["ideal_context"])

        answer = cache.get(key)

        if not answer:
            answer = generate_answer(g["query"], context)

            if answer is None:
                failed.append(key)
                continue

            cache[key] = answer
            save_cache(cache)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    return test_cases, failed


def run():
    goldens = load_goldens(GOLDEN_PATH)
    test_cases, failed = build_test_cases(goldens)

    print(f"Answered: {len(test_cases)}/{len(goldens)}")
    if failed:
        print("No answer produced for:", failed)

    if not test_cases:
        return {}

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=model,
            include_reason=True,
            async_mode=False,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=model,
            include_reason=True,
            async_mode=False,
        ),
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())