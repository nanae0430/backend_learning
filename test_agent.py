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
