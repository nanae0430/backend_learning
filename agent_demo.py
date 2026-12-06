from pathlib import Path
from openai import OpenAI
from dotenv import dotenv_values
import json


def calculator(a: float, b: float) -> float:
    return a + b


tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "b"],
            },
        },
    }
]

tool_registry = {
    "calculator": calculator,
}
config = dotenv_values(Path(__file__).resolve().parent / ".env")
# TODO 2: 获取 DEEPSEEK_API_KEY,DEEPSEEK_BASE_URL,DEEPSEEK_MODEL
api_key = config.get("DEEPSEEK_API_KEY")
base_url = config.get("DEEPSEEK_BASE_URL")
model = config.get("DEEPSEEK_MODEL") or "deepseek-flash"
# TODO 3: 初始化 OpenAI Client
# 如果 API Key 不存在，抛出 ValueError
if not api_key:
    raise ValueError("Missing DEEPSEEK_API_KEY in .env")
client = OpenAI(
    api_key=api_key,
    base_url=base_url or "https://api.deepseek.com",
    timeout=30.0,
    max_retries=2,
)
messages = [
    {
        "role": "user",
        "content": "Calculate 17.5 + 22.8 using the calculator tool.",
    }
]
response = client.chat.completions.create(
    model=model,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

message = response.choices[0].message
tool_call = message.tool_calls[0]

name = tool_call.function.name
arguments = json.loads(tool_call.function.arguments)
result = tool_registry[name](**arguments)

print("Tool result:", result)

messages.append(message)
messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(result)})

final_response = client.chat.completions.create(
    model=model,
    messages=messages,
    tools=tools,
    tool_choice="none",
)

print(final_response.choices[0].message.content)
