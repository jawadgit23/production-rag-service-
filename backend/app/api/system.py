"""Health and metrics endpoints."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from ..auth import current_user_id
from ..container import Container
from ..schemas import HealthOut
from .deps import get_container

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthOut, summary="Health check")
async def health(c: Container = Depends(get_container)) -> HealthOut:
    vs = await c.store.ping()
    try:
        db_ok = await asyncio.to_thread(lambda: c.db.get_user("health") is None)
    except Exception:  # noqa: BLE001
        db_ok = False
    return HealthOut(status="ok" if vs and db_ok else "degraded", provider=c.settings.provider_label,
                     vector_store=vs, database=db_ok)


@router.get("/metrics", summary="Latency (p50/p95), error rate, token usage and cost", tags=["system"])
async def metrics(_: str = Depends(current_user_id), c: Container = Depends(get_container)) -> dict:
    s = c.settings
    return c.metrics.snapshot(s.llm_input_price_per_m, s.llm_output_price_per_m)
