"""Shared fixtures: offline app (local providers, in-memory stores) and file builders."""
from __future__ import annotations

import io
import os

os.environ.setdefault("PROVIDER", "local")

import docx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_pdf(text: str, pages: int = 1) -> bytes:
    pdf = pymupdf.open()
    for i in range(pages):
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text if i == 0 else f"{text} (page {i + 1})", fontsize=11)
    return pdf.tobytes()


def make_docx(paragraphs: list[str], heading: str = "Notes") -> bytes:
    d = docx.Document()
    d.add_heading(heading, level=1)
    for p in paragraphs:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, 
        provider="local", environment="test", qdrant_path=":memory:", database_path=":memory:",
        upload_dir=str(tmp_path / "uploads"), similarity_threshold=0.25, rate_limit_requests=1000,
        jwt_secret="test-secret-not-for-production",
    )


@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def register(client: TestClient, email: str = "a@example.com", password: str = "password123") -> dict[str, str]:
    assert client.post("/api/auth/signup", json={"email": email, "password": password}).status_code == 201
    token = client.post("/api/auth/login", data={"username": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def auth(client):
    return register(client)


def upload(client, auth, name: str, data: bytes, ctype: str = "application/octet-stream"):
    return client.post("/api/documents/upload", headers=auth, files={"file": (name, data, ctype)})


PYTHON_TEXT = (
    "The Global Interpreter Lock (GIL) in CPython allows only one thread to execute Python bytecode at a time. "
    "A decorator is a function that wraps another function to extend its behaviour."
)
