from app.db.models import UserMemory
from sqlalchemy import select


def save_memory(db, user_id: int, key: str, value: str):
    memory = db.scalar(
        select(UserMemory).where(UserMemory.key == key, UserMemory.user_id == user_id)
    )
    if memory is not None:
        memory.value = value
    else:
        memory = UserMemory(user_id=user_id, key=key, value=value)
        db.add(memory)
    db.commit()
    db.refresh(memory)
    return memory


def load_memories(db, user_id: int) -> dict[str, str]:
    memories = db.scalars(select(UserMemory).where(UserMemory.user_id == user_id)).all()
    return {memory.key: memory.value for memory in memories}
