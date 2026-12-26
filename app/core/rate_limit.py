from app.core.redis_client import r
import time
from fastapi import HTTPException


def check_rate_limit(client_id: str, limit: int = 60):
    window = int(time.time()) // 60
    key = f"rate:ask:{client_id}:{window}"
    count = r.incr(key)
    if count == 1:
        r.expire(key, 120)
    if count > limit:
        raise HTTPException(status_code=429, detail="Too many requests")
