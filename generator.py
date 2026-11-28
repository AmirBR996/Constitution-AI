from dotenv import load_dotenv
import logging
from typing import Iterator

from litellm import Router
from langchain_litellm import ChatLiteLLMRouter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from prompt import SYSTEM_PROMPT_V2

load_dotenv()

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = SYSTEM_PROMPT_V2


model_list = [
    {
        "model_name": "llm-pool",
        "litellm_params": {
            "model": "groq/openai/gpt-oss-20b",
            "temperature": 0.3
        },
        "model_info": {"id": "groq-gpt-oss-20b"}
    },
    {
        "model_name": "gemini-fallback",
        "litellm_params": {
            "model": "gemini/gemini-3.8-flash",
            "reasoning_effort": "low"
        },
        "model_info": {"id": "gemini"}
    }
]

router = Router(
    model_list=model_list,
    routing_strategy="latency-based-routing",
    fallbacks=[{"llm-pool": ["gemini-fallback"]}],
    num_retries=1,
    timeout=30,
    allowed_fails=1,
    cooldown_time=60
)

llm = ChatLiteLLMRouter(
    router=router,
    model_name="llm-pool",
    max_tokens=500
)


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Retrieved Constitutional Context:

<context>
{context}
</context>

User Question:

<question>
{question}
</question>

Answer according to the system instructions.
"""
    )
])


chain = prompt | llm | StrOutputParser()


def generate(query: str, context: list[str]) -> str:
    context_text = "\n\n".join(context)
    return chain.invoke({
        "question": query,
        "context": context_text
    })


def generate_stream(query: str, context: list[str]):
    context_text = "\n\n".join(context)

    for chunk in chain.stream({
        "question": query,
        "context": context_text
    }):
        if chunk:
            yield chunk

