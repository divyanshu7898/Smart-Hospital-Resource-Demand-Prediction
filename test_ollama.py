from ollama import chat

MODEL = "qwen2.5:3b"

response = chat(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": (
                "Explain how AI can predict hospital bed demand "
                "in three simple bullet points."
            ),
        }
    ],
)

print(response.message.content)

