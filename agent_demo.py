from pathlib import Path
from openai import OpenAI
from dotenv import dotenv_values
import json
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from rag_service import RAGService
from dataclasses import asdict


def calculator(a: float, b: float) -> float:
    return a + b


def search_documents(query: str, top_k: int = 5) -> str:
    results = rag_service.search(query, top_k)
    print(f"Search query: {query}, top_k: {top_k}")

    for chunk, score in results[:3]:
        print(f"chunk_id: {chunk.chunk_id}")
        print(f"score: {score:.4f}")
        print(f"text: {chunk.text[:150]}")
        print("---")
    results = [
        {"chunk": asdict(chunk), "score": float(score)} for chunk, score in results
    ]
    return json.dumps(results)


def execute_tool(tool_call) -> str:
    # TODO 1: 获取工具名称
    # TODO 2: 判断工具是否存在
    # TODO 3: 解析 JSON
    # TODO 4: 使用 Pydantic 验证参数
    # TODO 5: 执行工具
    # TODO 6: 处理异常并返回字符串
    func_name = tool_call.function.name

    if func_name in tool_registry:
        try:
            arguments = json.loads(tool_call.function.arguments)
            valid_args = tool_schemas[func_name].model_validate(arguments)
            result = tool_registry[func_name](**valid_args.model_dump())

        except json.JSONDecodeError:
            result = "Invalid JSON arguments"
        except ValidationError:
            result = "Invalid tool arguments"

    else:
        result = f"Unknown tool: {func_name}"

    return str(result)


def run_agent(
    messages: list,
    client,
    model: str,
    max_steps: int = 5,
) -> str:

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message
        # TODO 1：保存 Assistant 消息
        messages.append(message)
        # TODO 2：如果没有 tool_calls，输出最终答案并退出循环
        if not message.tool_calls:
            return message.content

        # TODO 3：如果有 tool_calls，执行工具
        for tool_call in message.tool_calls:
            result = execute_tool(tool_call)

            # TODO 4：将工具结果加入 messages
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result}
            )
    else:
        return "Agent reached maximum steps without a final answer."


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: float = Field(strict=True)
    b: float = Field(strict=True)


class SearchDocumentsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(strict=True)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)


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
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "search documents for RAG",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "question"},
                    "top_k": {
                        "type": "integer",
                        "description": "number of k most relevant documents",
                    },
                },
                "required": ["query"],
            },
        },
    },
]

tool_registry = {
    "calculator": calculator,
    "search_documents": search_documents,
}
tool_schemas = {
    "calculator": CalculatorArgs,
    "search_documents": SearchDocumentsArgs,
}
# embeddings, chunks, bm25_index = rag_service.index_snapshot

# print("Total chunks:", len(chunks))
# print("Unique documents:", len({c.doc_id for c in chunks}))
# print("Embedding shape:", embeddings.shape)

if __name__ == "__main__":

    messages = [
        {
            "role": "user",
            "content": (
                "Search the documents for passages about "
                "Coriolanus and his conflict with the senators. "
                "Summarize the findings using only retrieved evidence."
            ),
        }
    ]
    max_steps = 5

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
    rag_service = RAGService(index_dir="indexes/20e988a3a5664a3ca8bd4d05e40e357c")

    print(run_agent(messages=messages, client=client, model=model, max_steps=max_steps))
