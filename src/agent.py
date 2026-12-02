
import json
import os

from ollama import chat

from src.hospital_tools import (
    get_hospital_summary,
    forecast_next_day,
    check_resource_shortage,
    get_recent_trend,
)

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_hospital_summary",
            "description": "Get a summary of current hospital resources and patient counts.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast_next_day",
            "description": "Forecast the next day's patient demand.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_resource_shortage",
            "description": "Check hospital bed, ICU, and staffing shortages.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_trend",
            "description": "Get the recent trend in patient demand.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

FUNCTIONS = {
    "get_hospital_summary": get_hospital_summary,
    "forecast_next_day": forecast_next_day,
    "check_resource_shortage": check_resource_shortage,
    "get_recent_trend": get_recent_trend,
}


def ask_agent(question):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a hospital resource analysis assistant. "
                "Use the available tools to answer questions about hospital data. "
                "Explain results clearly. The dataset is synthetic, not real hospital data. "
                "Do not present predictions as medical advice."
            ),
        },
        {"role": "user", "content": question},
    ]

    for _ in range(5):
        response = chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )

        message = response.message
        messages.append(message)

        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            return message.content or "I could not generate a response."

        for tool_call in tool_calls:
            name = tool_call.function.name
            arguments = tool_call.function.arguments or {}

            if name not in FUNCTIONS:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)

                    result = FUNCTIONS[name](**arguments)
                except Exception as exc:
                    result = {"error": str(exc)}

            messages.append(
                {
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps(result, default=str),
                }
            )

    return "I reached the tool-call limit. Please ask a more specific question."
