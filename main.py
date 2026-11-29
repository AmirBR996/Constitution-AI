from litellm import completion
from dotenv import load_dotenv

load_dotenv()

response = completion(
    model="nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
    messages=[
        {
            "role": "user",
            "content": "hello."
        }
    ],
    max_tokens=300
)

print(response.choices[0].message.content)