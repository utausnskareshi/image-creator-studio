"""生成パラメータのプリセット保存・読み込み。

同じキャラクター/構図を再現できるよう、生成時のパラメータ(seed含む)を名前付きで保存する。
保存先は data_dir/presets 配下(アンインストールで完全削除される)。
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from pathlib import Path

from pydantic import BaseModel

from .config import Settings
from .errors import InputValidationError

logger = logging.getLogger(__name__)


class Preset(BaseModel):
    """保存された生成プリセット。"""

    id: str
    name: str
    kind: str  # 対象画面の種別(text2img / img2img / pose / face / i2v / inpaint)
    params: dict[str, object]  # 生成パラメータ(seed等を含む任意のJSON)
    created_at: float  # 作成時刻(UNIX秒)


class PresetStore:
    """プリセットをファイル(data_dir/presets/<id>.json)で永続化する。"""

    def __init__(self, settings: Settings) -> None:
        self._dir = settings.presets_dir

    def _path(self, preset_id: str) -> Path:
        # クライアント由来IDをパスへ連結するためパストラバーサルを防ぐ(英数・_・- のみ許可)。
        if not re.fullmatch(r"[A-Za-z0-9_-]+", preset_id):
            raise InputValidationError(f"不正なプリセットIDです: {preset_id!r}")
        return self._dir / f"{preset_id}.json"

    def list_presets(self) -> list[Preset]:
        """保存済みプリセットを新しい順に返す(壊れたファイルはスキップ)。"""
        if not self._dir.exists():
            return []
        presets: list[Preset] = []
        for path in self._dir.glob("*.json"):
            try:
                presets.append(Preset.model_validate_json(path.read_text(encoding="utf-8")))
            except (ValueError, OSError) as exc:
                logger.warning("プリセットの読込に失敗しスキップします %s: %s", path.name, exc)
                continue
        presets.sort(key=lambda preset: preset.created_at, reverse=True)
        return presets

    def save(
        self, name: str, kind: str, params: dict[str, object], created_at: float, preset_id: str
    ) -> Preset:
        """プリセットを保存する(同じidなら上書き)。"""
        self._dir.mkdir(parents=True, exist_ok=True)
        preset = Preset(
            id=preset_id, name=name, kind=kind, params=params, created_at=created_at
        )
        # 一時ファイルへ書いてから os.replace で原子的に確定する。書込中のクラッシュや同一IDへの
        # 並行保存でも、読み手が 0 バイト/途中切れの不正JSONを観測して消失するのを防ぐ。
        path = self._path(preset_id)
        tmp = path.with_name(f"{preset_id}.json.tmp")  # list_presets の *.json グロブ対象外
        tmp.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
        try:
            os.replace(tmp, path)
        except OSError:
            # replace 失敗(Windowsで読み手が path を開いている等)。書込済み tmp を残さず後始末して再送出。
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        return preset

    def delete(self, preset_id: str) -> bool:
        """プリセットを削除する。存在しなければ False。"""
        path = self._path(preset_id)
        if path.exists():
            path.unlink()
            return True
        return False
