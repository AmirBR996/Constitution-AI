import logging
from typing import Iterator

from dotenv import load_dotenv
from litellm import Router
from langchain_litellm import ChatLiteLLMRouter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from prompt import SYSTEM_PROMPT_V3

load_dotenv()

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = SYSTEM_PROMPT_V3

model_list = [
    {
        "model_name": "llm-pool",
        "litellm_params": {"model": "groq/openai/gpt-oss-20b", "temperature": 0.3},
    },
    {
        "model_name": "nvidia-fallback",
        "litellm_params": {"model": "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b", "temperature": 0.3},
    },
    {
        "model_name": "gemini-fallback",
        "litellm_params": {"model": "gemini/gemini-3.8-flash", "temperature": 0.3},
    },
]

router = Router(
    model_list=model_list,
    fallbacks=[{"llm-pool": ["nvidia-fallback", "gemini-fallback"]}],
    num_retries=1,
    timeout=30,
    allowed_fails=1,
    cooldown_time=60,
)

llm = ChatLiteLLMRouter(router=router, model_name="llm-pool", max_tokens=500)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        "Retrieved Constitutional Context:\n\n"
        "<context>\n{context}\n</context>\n\n"
        "User Question:\n\n"
        "<question>\n{question}\n</question>\n\n"
        "Answer according to the system instructions."
    )
])

chain = prompt | llm | StrOutputParser()


def generate(query: str, context: str) -> str:
    try:
        return chain.invoke({"question": query, "context": context})
    except Exception:
        logger.exception("Generation failed")
        raise RuntimeError("Service not available (Models are busy).")


def generate_stream(query: str, context: str) -> Iterator[str]:
    try:
        for chunk in chain.stream({"question": query, "context": context}):
            if chunk:
                yield chunk
    except Exception:
        logger.exception("Streaming generation failed")
        raise RuntimeError("Service not available (Models are busy).")