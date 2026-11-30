"""List the models your Groq API key can use: ``python -m scripts.list_groq_models``."""
from __future__ import annotations

import httpx

from app.config import Settings

SKIP = ("whisper", "guard", "tts", "orpheus", "embed", "distil-whisper")


def main() -> None:
    s = Settings()
    if s.groq_api_key is None:
        raise SystemExit("GROQ_API_KEY is not set in backend/.env")
    resp = httpx.get(f"{s.groq_base_url.rstrip('/')}/models",
                     headers={"Authorization": f"Bearer {s.groq_api_key.get_secret_value()}"}, timeout=30)
    resp.raise_for_status()
    ids = sorted(m["id"] for m in resp.json()["data"])
    chat = [i for i in ids if not any(k in i.lower() for k in SKIP)]
    print("Chat-capable models (put one in GROQ_LLM_MODEL):")
    print(*chat, sep="\n")
    print(f"\nCurrently configured: {s.groq_llm_model} ->", "OK" if s.groq_llm_model in ids else "NOT AVAILABLE")


if __name__ == "__main__":
    main()
