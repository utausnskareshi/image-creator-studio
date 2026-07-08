"""生成プリセットAPI。パラメータの保存・一覧・削除を提供する。"""

from __future__ import annotations

import time
import uuid
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import get_settings
from ..errors import InputValidationError
from ..presets import Preset, PresetStore

router = APIRouter(prefix="/presets", tags=["presets"])


@lru_cache(maxsize=1)
def get_store() -> PresetStore:
    """PresetStore のシングルトン。"""
    return PresetStore(get_settings())


class SavePresetIn(BaseModel):
    """プリセット保存リクエスト。"""

    name: str
    kind: str
    params: dict[str, object]
    # 既存プリセットを上書きする場合に指定(省略時は新規作成)
    id: str | None = None


# 以下の3ハンドラは同期のファイルI/O(全プリセットJSONの読込/原子的書込/削除)のみを行うため、
# async ではなく通常の def で定義する。FastAPI は同期 def をスレッドプールで実行するため、
# 既定プリセット(数百件)の読込などのブロッキングI/Oでイベントループ(生成の進捗ポーリング等)を塞がない。
@router.get("", response_model=list[Preset])
def list_presets() -> list[Preset]:
    """保存済みプリセットを新しい順で返す。"""
    return get_store().list_presets()


@router.post("", response_model=Preset)
def save_preset(body: SavePresetIn) -> Preset:
    """プリセットを保存する。"""
    preset_id = body.id or uuid.uuid4().hex
    try:
        return get_store().save(body.name, body.kind, body.params, time.time(), preset_id)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/{preset_id}")
def delete_preset(preset_id: str) -> dict[str, str]:
    """プリセットを削除する。"""
    try:
        deleted = get_store().delete(preset_id)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="プリセットが見つかりません")
    return {"status": "ok"}
