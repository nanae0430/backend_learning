from redis_demo import r
import time
from fastapi import HTTPException


def check_rate_limit(client_id: str, limit: int = 60):
    window = int(time.time()) // 60
    key = f"rate:ask:{client_id}:{window}"
    r.incr(key)
    if r.get(key) == 1:
        r.expire(key, 120)
    if r.get(key) > limit:
        raise HTTPException(status_code=429, detail="Too many requests")
