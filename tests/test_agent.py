from unittest.mock import Mock, patch, call
from types import SimpleNamespace
from app.agent.runner import (
    run_agent,
    AgentContext,
    execute_tool,
    tool_registry,
    execute_tools_parallel,
)
from app.agent.session import trim_history, load_session, save_session, r
import pytest, time
from threading import Event, Lock
from openai.types.chat import ChatCompletionMessage


def test_excute_tool_error():
    context = AgentContext(rag_service=Mock())
    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="search_documents",
            arguments='{"query": "aaa"}',
        ),
    )
    search_mock = Mock()
    search_mock.side_effect = RuntimeError("Database connection failed")
    with patch.dict(tool_registry, {"search_documents": search_mock}):
        result, trace = execute_tool(tool_call, context=context)

        assert trace["status"] == "failed"
        assert search_mock.call_count == 1
        assert "Database connection failed" not in result


@pytest.mark.parametrize(
    "side_effect,call_count,attempts",
    [
        [
            ["40.3"],
            1,
            1,
        ],
        [
            [
                TimeoutError("Request timeout"),
                TimeoutError("Request timeout"),
                "40.3",
            ],
            3,
            3,
        ],
        [
            [
                TimeoutError("Request timeout"),
                TimeoutError("Request timeout"),
                TimeoutError("Request timeout"),
            ],
            3,
            3,
        ],
        [
            [RuntimeError("ssss")],
            1,
            1,
        ],
    ],
)
def test_execute_tool_attempt(side_effect, attempts, call_count):
    context = AgentContext(rag_service=Mock())
    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="calculator",
            arguments='{"a": 17.5, "b": 22.8}',
        ),
    )
    search_mock = Mock()

    search_mock.side_effect = side_effect
    with (
        patch("app.agent.runner.time.sleep") as sleep_mock,
        patch.dict(tool_registry, {"calculator": search_mock}),
    ):
        result, trace = execute_tool(tool_call, context=context)

        assert search_mock.call_count == call_count
        assert trace["attempts"] == attempts


def test_execute_tool_timeout():
    context = AgentContext(rag_service=Mock())
    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="calculator",
            arguments='{"a": 17.5, "b": 22.8}',
        ),
    )
    search_mock = Mock()

    search_mock.side_effect = [
        TimeoutError("Request timeout"),
        TimeoutError("Request timeout"),
        "40.3",
    ]
    with (
        patch.dict(tool_registry, {"calculator": search_mock}),
        patch("app.agent.runner.random.uniform", side_effect=[0.3, 1.2]) as random_mock,
        patch("app.agent.runner.time.sleep") as sleep_mock,
    ):
        result, trace = execute_tool(tool_call, context=context)

        assert search_mock.call_count == 3
        assert result == "40.3"
        assert trace["status"] == "success"
        assert sleep_mock.call_count == 2
        assert random_mock.call_count == 2
        assert sleep_mock.call_args_list == [
            call(0.3),
            call(1.2),
        ]
        assert random_mock.call_args_list == [
            call(0, 1),
            call(0, 2),
        ]


def test_session():
    messages = [
        {"role": "user", "content": "17.5 + 22.8"},
        {"role": "assistant", "content": "40.3"},
    ]
    save_session("test001", messages)
    restored = load_session("test001")

    assert restored == messages
    assert load_session("nonexistent") == []
    assert 3500 < r.ttl("agent:session:test001") <= 3600
    from openai.types.chat import ChatCompletionMessage

    messages = [
        {"role": "user", "content": "Q1"},
        ChatCompletionMessage(role="assistant", content="A1"),
        {"role": "user", "content": "Q2"},
        ChatCompletionMessage(role="assistant", content="A2"),
    ]

    result = trim_history(messages, max_turns=1)

    assert result == messages[2:]
    assert result[1].role == "assistant"


def test_agent_without_tool_calls():
    # 1. 模拟 DeepSeek 返回的消息
    message = SimpleNamespace(
        content="Hi!",
        tool_calls=None,
    )

    # 2. 模拟 API 返回结构
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])

    # 3. 创建假的 Client
    client = Mock()
    client.chat.completions.create.return_value = response

    # 4. 创建假的依赖
    context = AgentContext(rag_service=Mock())

    # 5. 运行 Agent
    result = run_agent(
        messages=[{"role": "user", "content": "Hello"}],
        client=client,
        model="test-model",
        context=context,
    )

    # 6. 检查结果
    assert result.answer == "Hi!"
    assert result.status == "completed"
    assert result.steps == 1
    assert client.chat.completions.create.call_count == 1
    assert len(result.traces) == 0


def test_agent_with_tool_calls():
    tool_call = {
        "id": "call_001",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": '{"a": 17.5, "b": 22.8}',
        },
    }
    messages = [{"role": "user", "content": "Caculate 17.5 + 22.8"}]
    message_1 = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[tool_call],
    )
    message_2 = SimpleNamespace(tool_calls=None, content="40.3")

    response_1 = SimpleNamespace(choices=[SimpleNamespace(message=message_1)])
    response_2 = SimpleNamespace(choices=[SimpleNamespace(message=message_2)])
    client = Mock()
    client.chat.completions.create.side_effect = [
        response_1,
        response_2,
    ]
    result = run_agent(
        messages=messages,
        client=client,
        model="test_model",
        context=AgentContext(rag_service=Mock()),
    )
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call_001",
        "content": "40.3",
    }
    assert result.answer == "40.3"
    assert client.chat.completions.create.call_count == 2
    assert message_1 in messages
    assert result.tool_calls_count == len(result.traces)
    assert result.traces[0]["tool_name"] == "calculator"
    assert result.traces[0]["tool_call_id"] == "call_001"
    assert result.traces[0]["status"] == "success"
    assert isinstance(result.traces[0]["elapsed"], float)
    assert result.traces[0]["elapsed"] >= 0


def test_agent_unknown_tool():
    tool_call = {
        "id": "call_001",
        "type": "function",
        "function": {
            "name": "unknown_tool",
            "arguments": '{"a": 17.5, "b": 22.8}',
        },
    }
    messages = [{"role": "user", "content": "Caculate 17.5 + 22.8"}]
    # TODO 2：模拟第一轮 LLM 请求调用未知工具
    message_1 = ChatCompletionMessage(
        role="assistant", content=None, tool_calls=[tool_call]
    )
    response_1 = SimpleNamespace(choices=[SimpleNamespace(message=message_1)])
    # TODO 3：模拟第二轮 LLM 返回最终答案
    message_2 = SimpleNamespace(tool_calls=None, content="Unknown tool: unknown_tool")
    response_2 = SimpleNamespace(choices=[SimpleNamespace(message=message_2)])
    # TODO 4：使用 side_effect 设置两轮响应
    client = Mock()
    client.chat.completions.create.side_effect = [
        response_1,
        response_2,
    ]
    # TODO 5：调用 run_agent()
    result = run_agent(
        messages=messages,
        client=client,
        model="test model",
        context=AgentContext(rag_service=Mock()),
    )
    # TODO 6：检查 Tool Message 是否包含错误信息
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call_001",
        "content": "Unknown tool: unknown_tool",
    }
    assert client.chat.completions.create.call_count == 2
    assert result.answer == "Unknown tool: unknown_tool"


@pytest.mark.parametrize(
    "arguments, expected_result",
    [
        ('{"a": 17.5, "b": }', "Invalid JSON arguments"),
        ('{"a": 17.5}', "Invalid tool arguments"),
    ],
)
def test_agent_invalid_json(arguments, expected_result):
    # TODO 1：构造 unknown_tool 的 Tool Call
    tool_call = {
        "id": "call_001",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": arguments,
        },
    }
    messages = [{"role": "user", "content": "Caculate 17.5 + 22.8"}]
    # TODO 2：模拟第一轮 LLM 请求调用未知工具
    message_1 = ChatCompletionMessage(
        role="assistant", content=None, tool_calls=[tool_call]
    )
    response_1 = SimpleNamespace(choices=[SimpleNamespace(message=message_1)])
    # TODO 3：模拟第二轮 LLM 返回最终答案
    message_2 = SimpleNamespace(tool_calls=None, content=expected_result)
    response_2 = SimpleNamespace(choices=[SimpleNamespace(message=message_2)])
    # TODO 4：使用 side_effect 设置两轮响应
    client = Mock()
    client.chat.completions.create.side_effect = [
        response_1,
        response_2,
    ]
    # TODO 5：调用 run_agent()
    result = run_agent(
        messages=messages,
        client=client,
        model="test model",
        context=AgentContext(rag_service=Mock()),
    )
    # TODO 6：检查 Tool Message 是否包含错误信息
    assert client.chat.completions.create.call_count == 2
    assert messages[2]["content"] == expected_result
    assert result.answer == expected_result
    assert result.traces[0]["status"] == "failed"
    assert result.traces[0]["attempts"] == 0


@pytest.mark.parametrize(
    "prompt_tokens,completion_tokens,total_tokens",
    [[100, 200, 300], [200, 800, 1000], [800, 300, 1100]],
)
def test_agent_final_answer(prompt_tokens, completion_tokens, total_tokens):
    message = SimpleNamespace(tool_calls=None, content="final answer")
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)
    messages = [{"role": "user", "content": "Q1"}]
    client = Mock()
    client.chat.completions.create.side_effect = [response]
    result = run_agent(
        messages=messages,
        client=client,
        model="test model",
        context=AgentContext(rag_service=Mock()),
        max_total_tokens=1000,
    )
    assert result.answer == "final answer"
    assert result.status == "completed"


@pytest.mark.parametrize(
    "prompt_tokens,completion_tokens,total_tokens", [[800, 300, 1100]]
)
def test_agent_overbudget_tool_calls(prompt_tokens, completion_tokens, total_tokens):
    message = SimpleNamespace(tool_calls=None, content="final answer")
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="calculator",
            arguments='{"a": 17.5, "b": 111}',
        ),
    )
    message = SimpleNamespace(tool_calls=[tool_call], content=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)
    client = Mock()
    messages = [{"role": "user", "content": "Q1"}]
    client.chat.completions.create.side_effect = [response]
    result = run_agent(
        messages=messages,
        client=client,
        model="test model",
        context=AgentContext(rag_service=Mock()),
        max_total_tokens=1000,
    )
    assert result.answer == "Agent reached maximum tokens without a final answer."
    assert result.status == "token_budget_exceeded"
    assert result.tool_calls_count == 0
    assert len(result.traces) == 0
    assert len(messages) == 1
    assert client.chat.completions.create.call_count == 1


def test_execute_tools_parallel_order(monkeypatch):
    second_finished = Event()
    completion_order = []

    def fake_execute_tool(tool_call, context):

        if tool_call.id == "call_001":
            assert second_finished.wait(timeout=2)
            completion_order.append(tool_call.id)

        else:
            completion_order.append(tool_call.id)
            second_finished.set()

        return (
            f"result-{tool_call.id}",
            {"tool_call_id": tool_call.id},
        )

    monkeypatch.setattr(
        "app.agent.runner.execute_tool",
        fake_execute_tool,
    )

    tool_calls = [
        SimpleNamespace(id="call_001"),
        SimpleNamespace(id="call_002"),
    ]

    results = execute_tools_parallel(
        tool_calls,
        context=None,
        max_workers=2,
    )

    # 检查实际完成顺序
    assert completion_order == ["call_002", "call_001"]

    # 检查最终返回顺序
    assert results[0][1]["tool_call_id"] == "call_001"
    assert results[1][1]["tool_call_id"] == "call_002"


def test_execute_tools_parallel_max_workers(monkeypatch):
    active = 0
    max_active = 0
    lock = Lock()

    def fake_execute_tool(tool_call, context):
        nonlocal active, max_active

        with lock:
            active += 1
            max_active = max(max_active, active)

        time.sleep(0.05)

        with lock:
            active -= 1

        return "success", {"status": "success"}

    monkeypatch.setattr(
        "app.agent.runner.execute_tool",
        fake_execute_tool,
    )

    tool_calls = [SimpleNamespace(id=f"call_{i}") for i in range(6)]

    results = execute_tools_parallel(
        tool_calls,
        context=None,
        max_workers=2,
    )

    assert len(results) == 6
    assert max_active <= 2
    assert max_active == 2


def test_agent_multiple_tool_calls(monkeypatch):
    # Arrange 1：准备两个 Tool Calls
    tool_call_1 = {
        "id": "call_001",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": '{"a": 17.5, "b": 22.8}',
        },
    }

    tool_call_2 = {
        "id": "call_002",
        "type": "function",
        "function": {
            "name": "search_documents",
            "arguments": '{"query": "Transformer"}',
        },
    }

    # Arrange 2：模拟工具执行结果
    def fake_execute_tools_parallel(tool_calls, context):
        return [
            (
                "40.3",
                {
                    "tool_name": "calculator",
                    "tool_call_id": "call_001",
                    "status": "success",
                    "attempts": 1,
                },
            ),
            (
                "Transformer介绍",
                {
                    "tool_name": "search_documents",
                    "tool_call_id": "call_002",
                    "status": "success",
                    "attempts": 1,
                },
            ),
        ]

    # 临时替换真正的并行执行器
    monkeypatch.setattr(
        "app.agent.runner.execute_tools_parallel",
        fake_execute_tools_parallel,
    )

    # Arrange 3：模拟两轮 LLM 响应
    message_1 = ChatCompletionMessage(
        role="assistant",
        tool_calls=[tool_call_1, tool_call_2],
        content=None,
    )

    message_2 = SimpleNamespace(
        tool_calls=None,
        content="最终答案",
    )

    response_1 = SimpleNamespace(choices=[SimpleNamespace(message=message_1)])

    response_2 = SimpleNamespace(choices=[SimpleNamespace(message=message_2)])

    client = Mock()
    client.chat.completions.create.side_effect = [
        response_1,
        response_2,
    ]

    messages = [{"role": "user", "content": "计算并搜索"}]
    context = AgentContext(rag_service=Mock())

    # Act：执行 Agent
    result = run_agent(
        messages=messages,
        client=client,
        model="test-model",
        context=context,
    )

    # Assert：检查结果
    assert result.answer == "最终答案"
    assert result.status == "completed"
    assert result.tool_calls_count == 2
    assert len(result.traces) == 2

    tool_messages = [
        m for m in messages if isinstance(m, dict) and m.get("role") == "tool"
    ]

    assert len(tool_messages) == 2
    assert tool_messages[0]["tool_call_id"] == "call_001"
    assert tool_messages[1]["tool_call_id"] == "call_002"

    assert client.chat.completions.create.call_count == 2


if __name__ == "__main__":
    from app.agent.runner import serialize_messages
    import json

    messages = [
        {"role": "user", "content": "Calculate 17.5 + 22.8"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"a":17.5,"b":22.8}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_001", "content": "40.3"},
    ]

    serialized = serialize_messages(messages)
    restored = json.loads(serialized)

    assert restored == messages
    assert restored[1]["tool_calls"][0]["function"]["name"] == "calculator"
    assert restored[2]["tool_call_id"] == "call_001"
