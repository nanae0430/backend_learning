import json
from redis_demo import r
from agent_demo import serialize_messages


def save_session(session_id: str, messages: list):
    # TODO 1：构造 Redis Key
    # 格式 agent:session:{session_id}
    key = f"agent:session:{session_id}"
    # TODO 2：序列化 messages
    serialized_messages = serialize_messages(messages)
    # TODO 3：使用 r.set() 保存
    # 设置 ex=3600，即一小时过期
    r.set(key, serialized_messages, ex=3600)


def load_session(session_id: str) -> list:
    # TODO 1：构造相同的 Redis Key
    key = f"agent:session:{session_id}"
    # TODO 2：使用 r.get() 读取
    result = r.get(key)
    # TODO 3：如果 Key 不存在，返回 []
    if result is None:
        return []

    # TODO 4：如果存在，使用 json.loads() 恢复列表
    else:
        return json.loads(result)


def trim_history(messages: list, max_turns: int = 5) -> list:
    # TODO 1：找到所有 role == "user" 的消息位置
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    user_indices = [
        i for i, message in enumerate(messages) if message["role"] == "user"
    ]
    # TODO 2：如果用户轮数不超过 max_turns，直接返回
    if len(user_indices) <= max_turns:
        return messages[:]
    # TODO 3：如果超过，只保留最近 max_turns 轮对话
    # TODO 4：返回裁剪后的列表
    else:
        start = user_indices[-max_turns]
        return messages[start:]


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

    messages = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        {"role": "assistant", "content": "A2"},
        {"role": "user", "content": "Q3"},
        {"role": "assistant", "content": "A3"},
    ]

    result = trim_history(messages, max_turns=2)

    assert result == messages[2:]
    assert len(result) == 6
