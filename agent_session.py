import json
from redis_demo import r
from agent_demo import serialize_messages, estimate_tokens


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
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    user_indices = []

    for i, message in enumerate(messages):
        if isinstance(message, dict):
            role = message.get("role")
        else:
            role = getattr(message, "role", None)

        if role == "user":
            user_indices.append(i)

    if len(user_indices) <= max_turns:
        return messages[:]

    start = user_indices[-max_turns]
    return messages[start:]


def trim_history_by_tokens(messages: list, max_context_tokens: int) -> list:
    tokens = estimate_tokens(messages)
    if tokens < max_context_tokens:
        return messages
    user_indices = []

    for i, message in enumerate(messages):
        if isinstance(message, dict):
            role = message.get("role")
        else:
            role = getattr(message, "role", None)

        if role == "user":
            user_indices.append(i)
    for idx in user_indices[1:]:
        if estimate_tokens(messages[idx:]) <= max_context_tokens:
            return messages[idx:]
    else:
        return messages[idx:]
