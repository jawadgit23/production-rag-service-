"""Password hashing (scrypt) and JWT helpers plus the auth dependency."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer

from .config import Settings
from .errors import Unauthorized

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str) -> str:
    """Return ``salt$hash`` (base64) using scrypt; plaintext is never stored."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def verify_password(password: str, stored: str) -> bool:
    """Constant-time password check."""
    try:
        salt_b64, hash_b64 = stored.split("$")
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(hash_b64)
    except ValueError:
        return False
    actual = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return hmac.compare_digest(actual, expected)


def create_access_token(user_id: str, settings: Settings) -> str:
    """Issue a signed JWT with an expiry."""
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    return jwt.encode(
        {"sub": user_id, "exp": exp}, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def decode_token(token: str, settings: Settings) -> str:
    """Validate a JWT and return the user id, or raise :class:`Unauthorized`."""
    try:
        payload = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise Unauthorized("Invalid or expired token.", headers={"WWW-Authenticate": "Bearer"}) from exc
    sub = payload.get("sub")
    if not sub:
        raise Unauthorized("Invalid token payload.", headers={"WWW-Authenticate": "Bearer"})
    return str(sub)


async def current_user_id(request: Request, token: str | None = Depends(oauth2_scheme)) -> str:
    """FastAPI dependency: the authenticated user's id (401 otherwise)."""
    if not token:
        raise Unauthorized("Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    container = request.app.state.container
    user_id = decode_token(token, container.settings)
    if container.db.get_user(user_id) is None:
        raise Unauthorized("User no longer exists.", headers={"WWW-Authenticate": "Bearer"})
    return user_id
