"""同梱モデルカタログ(catalog.json)の読み込みと参照。

カタログはコードと分離した JSON データとして持ち、pydantic で検証する。
これにより、モデルのメタ情報(リポジトリ名やファイル名)を後から安全に更新できる。
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

from .types import ModelEntry


@lru_cache(maxsize=1)
def load_catalog() -> list[ModelEntry]:
    """同梱の catalog.json を読み込み、pydanticで検証して返す。

    Raises:
        ValueError: カタログのスキーマが不正な場合(pydanticの検証エラーを含む)。
    """
    catalog_text = (
        resources.files("ics_backend.models").joinpath("catalog.json").read_text(encoding="utf-8")
    )
    raw_items = json.loads(catalog_text)
    if not isinstance(raw_items, list):
        raise ValueError("catalog.json はモデル定義の配列である必要があります")
    return [ModelEntry.model_validate(item) for item in raw_items]


def get_entry(model_id: str) -> ModelEntry | None:
    """IDでモデル定義を1件取得する(無ければ None)。"""
    for entry in load_catalog():
        if entry.id == model_id:
            return entry
    return None
