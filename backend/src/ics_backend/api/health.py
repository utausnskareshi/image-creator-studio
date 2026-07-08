"""ヘルスチェックAPI。フロントがbackendの起動完了を確認するために使う。"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from .. import __version__

router = APIRouter(tags=["health"])


class HealthOut(BaseModel):
    """ヘルスチェックの応答。"""

    status: str
    version: str


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    """backendが稼働中であることを返す。"""
    return HealthOut(status="ok", version=__version__)
