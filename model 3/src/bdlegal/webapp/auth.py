"""Password hashing and signed session tokens (standard library only).

* Passwords are hashed with PBKDF2-HMAC-SHA256 and a random salt.
* Session tokens are ``payload.signature`` where the payload holds the user id
  and expiry time and the signature is an HMAC-SHA256 with a server secret.

The secret comes from the ``APP_SECRET_KEY`` environment variable. If it is not
set, a random secret is generated once and kept in ``data/app/secret.key`` so
that logins survive a server restart.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

from . import db

PBKDF2_ITERATIONS = 200_000
TOKEN_TTL_SECONDS = 30 * 24 * 3600  # 30 days

_secret_cache: bytes | None = None


def _secret() -> bytes:
    global _secret_cache
    env_secret = os.environ.get("APP_SECRET_KEY")
    if env_secret:
        return env_secret.encode("utf-8")
    if _secret_cache is None:
        path = Path(db.db_path()).parent / "secret.key"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(secrets.token_hex(32), encoding="utf-8")
        _secret_cache = path.read_text(encoding="utf-8").strip().encode("utf-8")
    return _secret_cache


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
    )
    return hmac.compare_digest(digest.hex(), digest_hex)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user_id: str, ttl: int = TOKEN_TTL_SECONDS) -> str:
    payload = _b64(json.dumps({"uid": user_id, "exp": int(time.time()) + ttl}).encode("utf-8"))
    signature = _b64(hmac.new(_secret(), payload.encode("ascii"), hashlib.sha256).digest())
    return f"{payload}.{signature}"


def read_token(token: str) -> str | None:
    """Return the user id inside a valid, unexpired token, else ``None``."""
    try:
        payload, signature = token.split(".")
        expected = _b64(hmac.new(_secret(), payload.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        data = json.loads(_unb64(payload))
        if int(data.get("exp", 0)) < time.time():
            return None
        return str(data["uid"])
    except Exception:
        return None
