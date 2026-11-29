from dotenv import load_dotenv
from groq import Groq
from deepeval.models import DeepEvalBaseLLM
load_dotenv()

class Judge(DeepEvalBaseLLM):
    def __init__(self):
        self.client = Groq()
        self.model = "openai/gpt-oss-120b"

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model