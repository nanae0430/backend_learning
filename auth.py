from pwdlib import PasswordHash
import secrets, jwt
from datetime import datetime, timedelta, timezone
from dotenv import dotenv_values
from pathlib import Path
from jwt import InvalidTokenError
from fastapi import HTTPException

config = dotenv_values(Path(__file__).resolve().parent / ".env")
secret_key = config.get("JWT_SECRET_KEY")
passwordhash = PasswordHash.recommended()
if secret_key is None:
    raise KeyError("JWT_SECRET_KEY not in .env")


def hash_password(password: str) -> str:
    return passwordhash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return passwordhash.verify(password, hashed_password)


def test_password():
    hashed = hash_password("password123")

    assert verify_password("password123", hashed)
    assert not verify_password("wrongpassword", hashed)


def create_access_token(user_id: int) -> str:
    now = datetime.now(tz=timezone(timedelta(hours=8)))
    expire_at = now + timedelta(minutes=30)
    payload = {"sub": str(user_id), "exp": expire_at}
    token = jwt.encode(payload, secret_key, algorithm="HS256")
    return token


def decode_access_token(token: str) -> int:
    try:
        payload = jwt.decode(token, secret_key, algorithms=["HS256"])
        user_id = int(payload["sub"])
        if user_id <= 0:
            raise HTTPException(status_code=401, detail="Invalid user ID")
    except (InvalidTokenError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc
    return user_id
