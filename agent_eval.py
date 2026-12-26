from agent_demo import AgentContext, run_agent
import time

eval_data = [
    {
        "id": "calc_01",
        "question": "使用计算器计算17.5+22.8，只返回数字",
        "expected_answer": "40.3",
        "expected_tools": ["calculator"],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "calc_02",
        "question": "使用计算器计算17.5+22.8+11，只返回数字",
        "expected_answer": "51.3",
        "expected_tools": ["calculator", "calculator"],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "chat_01",
        "question": "只回复你好，不调用工具",
        "expected_answer": "你好",
        "expected_tools": [],
        "expected_status": "completed",
        "rag_mode": False,
    },
    {
        "id": "rag_01",
        "question": "罗密欧属于哪个家族？",
        "expected_answer": "蒙太古家族（Montague）",
        "expected_tools": ["search_documents"],
        "expected_status": "completed",
        "rag_mode": True,
    },
    {
        "id": "rag_02",
        "question": "罗密欧和朱丽叶分别属于哪个家族？为什么他们的爱情受到阻碍？",
        "expected_answer": "罗密欧属于蒙太古家族，朱丽叶属于凯普莱特家族，两家存在世仇",
        "expected_tools": ["search_documents"],
        "expected_status": "completed",
        "rag_mode": True,
    },
    {
        "id": "rag_03",
        "question": "讲述一下初音未来的故事",
        "expected_answer": "知识库证据不足，无法可靠回答",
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
            messages=messages, client=client, context=context, rag_mode=eval["rag_mode"]
        )
        acatual_tools = [trace.get("tool_name") for trace in result.traces]
        results.append(
            {
                "id": eval["id"],
                "answer": result.answer,
                "expected_answer": eval["expected_answer"],
                "status": result.status,
                "status_ok": result.status == eval["expected_status"],
                "actual_tools": acatual_tools,
                "total_tokens": result.total_tokens,
                "tool_calls_count": result.tool_calls_count,
                "elapsed": time.perf_counter() - start,
            }
        )
    return results
