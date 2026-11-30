"""Signup / login endpoints."""
from __future__ import annotations

import asyncio
import sqlite3
import uuid

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm

from ..auth import create_access_token, hash_password, verify_password
from ..container import Container
from ..errors import Conflict, Unauthorized
from ..schemas import ErrorResponse, SignupRequest, TokenOut, UserOut
from .deps import get_container

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/signup", response_model=UserOut, status_code=status.HTTP_201_CREATED,
             responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}, summary="Create an account")
async def signup(body: SignupRequest, c: Container = Depends(get_container)) -> UserOut:
    """Register with email + password (stored only as a scrypt hash)."""
    user_id = uuid.uuid4().hex
    pw_hash = await asyncio.to_thread(hash_password, body.password)
    try:
        await asyncio.to_thread(c.db.create_user, user_id, body.email.lower(), pw_hash)
    except sqlite3.IntegrityError as exc:
        raise Conflict("An account with this email already exists.") from exc
    return UserOut(user_id=user_id, email=body.email.lower())


@router.post("/login", response_model=TokenOut, responses={401: {"model": ErrorResponse}}, summary="Log in and get a JWT")
async def login(form: OAuth2PasswordRequestForm = Depends(), c: Container = Depends(get_container)) -> TokenOut:
    """OAuth2 password form: ``username`` is the email. Returns a bearer token."""
    user = await asyncio.to_thread(c.db.get_user_by_email, form.username.lower())
    ok = user and await asyncio.to_thread(verify_password, form.password, user["password_hash"])
    if not ok:
        raise Unauthorized("Incorrect email or password.")
    return TokenOut(access_token=create_access_token(user["user_id"], c.settings))
