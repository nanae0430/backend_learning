from pwdlib import PasswordHash

passwordhash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    return passwordhash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return passwordhash.verify(password, hashed_password)


def test_password():
    hashed = hash_password("password123")

    assert verify_password("password123", hashed)
    assert not verify_password("wrongpassword", hashed)
