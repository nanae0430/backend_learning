from unittest.mock import Mock
from types import SimpleNamespace
from agent_demo import run_agent, AgentContext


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
    assert result == "Hi!"
    assert client.chat.completions.create.call_count == 1


def test_agent_with_tool_calls():
    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="calculator",
            arguments='{"a": 17.5, "b": 22.8}',
        ),
    )
    messages = [{"role": "user", "content": "Caculate 17.5 + 22.8"}]
    message_1 = SimpleNamespace(tool_calls=[tool_call], content=None)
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
    assert result == "40.3"
    assert client.chat.completions.create.call_count == 2
    assert message_1 in messages
