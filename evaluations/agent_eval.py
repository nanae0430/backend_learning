from app.core.paths import PROJECT_ROOT
from app.agent.runner import AgentContext, run_agent
import time
from collections import Counter
from dotenv import dotenv_values
from pathlib import Path
from app.services.rag_service import RAGService
from openai import OpenAI
import logging

logging.getLogger("app.agent").setLevel(logging.WARNING)
eval_data = [
    {
        "id": "calc_01",
        "question": "使用计算器计算17.5+22.8，只返回数字",
        "expected_answer": "40.3",
        "expected_keywords": ["40.3"],
        "expected_tools": ["calculator"],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "calc_02",
        "question": "使用计算器计算17.5+22.8+11，只返回数字",
        "expected_answer": "51.3",
        "expected_keywords": ["51.3"],
        "expected_tools": ["calculator", "calculator"],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "chat_01",
        "question": "只回复你好，不调用工具",
        "expected_answer": "你好",
        "expected_keywords": ["你好"],
        "expected_tools": [],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "rag_01",
        "question": "罗密欧属于哪个家族？",
        "expected_answer": "蒙太古家族（Montague）",
        "expected_keywords": ["蒙太古家族"],
        "expected_tools": ["search_documents"],
        "expected_status": "completed",
        "rag_mode": True,
    },
    {
        "id": "rag_02",
        "question": "罗密欧和朱丽叶分别属于哪个家族？为什么他们的爱情受到阻碍？",
        "expected_answer": "罗密欧属于蒙太古家族，朱丽叶属于凯普莱特家族，两家存在世仇",
        "expected_keywords": ["蒙太古", "凯普莱特", "世仇"],
        "expected_tools": ["search_documents"],
        "expected_status": "completed",
        "rag_mode": True,
    },
    {
        "id": "rag_03",
        "question": "讲述一下初音未来的故事",
        "expected_answer": "知识库证据不足，无法可靠回答",
        "expected_keywords": ["证据不足"],
        "expected_tools": ["search_documents"],
        "expected_status": "insufficient_evidence",
        "rag_mode": True,
    },
]


def run_eval(
    eval_data: list[dict],
    client,
    model: str,
    context: AgentContext,
) -> list[dict]:
    results = []
    for eval in eval_data:
        start = time.perf_counter()
        messages = [{"role": "user", "content": eval["question"]}]
        result = run_agent(
            messages=messages,
            client=client,
            model=model,
            context=context,
            rag_mode=eval["rag_mode"],
            max_context_tokens=100000,
        )

        actual_tools = [trace.get("tool_name") for trace in result.traces]
        results.append(
            {
                "id": eval["id"],
                "answer": result.answer,
                "expected_answer": eval["expected_answer"],
                "answer_ok": evaluate_answer(result.answer, eval["expected_keywords"]),
                "status": result.status,
                "status_ok": result.status == eval["expected_status"],
                "actual_tools": actual_tools,
                "expected_tools": eval["expected_tools"],
                "tools_ok": evaluate_tools(eval["expected_tools"], actual_tools),
                "total_tokens": result.total_tokens,
                "tool_calls_count": result.tool_calls_count,
                "elapsed": time.perf_counter() - start,
            }
        )
    return results


def evaluate_tools(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:
    expected_tools_counter = Counter(expected_tools)
    actual_tools_counter = Counter(actual_tools)
    results = []
    for tool in expected_tools_counter:
        if tool not in actual_tools_counter:
            return False
    for tool, times in actual_tools_counter.items():
        results.append(
            tool in expected_tools_counter and times >= expected_tools_counter.get(tool)
        )
    return all(results)


def summarize_results(results: list[dict]) -> dict:
    total_cases = len(results)
    success_rate = (
        sum(
            result["status_ok"] and result["tools_ok"] and result["answer_ok"]
            for result in results
        )
        / total_cases
    )
    tool_selection_accuracy = (
        sum(result["tools_ok"] for result in results) / total_cases
    )
    avg_total_tokens = sum(result["total_tokens"] for result in results) / total_cases
    avg_tool_calls = sum(result["tool_calls_count"] for result in results) / total_cases
    avg_elapsed = sum(result["elapsed"] for result in results) / total_cases
    return {
        "total_cases": total_cases,
        "success_rate": success_rate,
        "tool_selection_accuracy": tool_selection_accuracy,
        "avg_total_tokens": avg_total_tokens,
        "avg_tool_calls": avg_tool_calls,
        "avg_elapsed": avg_elapsed,
    }


def evaluate_answer(answer: str, expected_keywords: list[str]) -> bool:

    return all(keyword in answer for keyword in expected_keywords)


if __name__ == "__main__":
    rag_service = RAGService(index_dir="indexes/20e988a3a5664a3ca8bd4d05e40e357c")
    context = AgentContext(rag_service)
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

    config = dotenv_values(PROJECT_ROOT / ".env")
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
    results = run_eval(eval_data=eval_data, client=client, model=model, context=context)
    for result in results:
        print(result)
    print(summarize_results(results))
