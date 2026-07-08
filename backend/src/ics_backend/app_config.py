"""アプリのユーザー設定(低メモリモード等)の永続化。

data_dir/app_config.json に保持する(アンインストールで完全削除される)。読み書きの失敗や
不正な内容でもアプリ動作を止めないよう、読取りは安全な既定値へフォールバックする。
"""

from __future__ import annotations

import contextlib
import json
import logging
import os

from .config import Settings

logger = logging.getLogger(__name__)

_LOW_MEMORY_KEY = "low_memory_mode"


def _load(settings: Settings) -> dict[str, object]:
    """app_config.json を辞書として読む(存在しない/不正なら空辞書)。"""
    path = settings.app_config_file
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("app_config.json の読込に失敗しました(既定で継続): %s", exc)
        return {}
    return data if isinstance(data, dict) else {}


def read_low_memory_mode(settings: Settings) -> bool:
    """低メモリモード設定を読む(既定 False)。

    有効時は ComfyUI 起動フラグに --cache-none を付与し、8GB VRAM 機に多い低RAM環境での
    RAM枯渇→スワップを避ける(速度は犠牲)。
    """
    return bool(_load(settings).get(_LOW_MEMORY_KEY, False))


def write_low_memory_mode(settings: Settings, enabled: bool) -> None:
    """低メモリモード設定を保存する(他キーは保持)。反映には ComfyUI の再起動が必要。

    一時ファイルへ書いてから os.replace で原子的に差し替える。write_text による直接上書きは
    書込途中のクラッシュ/電源断で app_config.json が途中切れになり、_load が空辞書へフォールバック
    して、ユーザーが有効化した低メモリ設定が黙って無効へ戻る(低RAM機でのRAM枯渇再発)ため
    (PresetStore.save と同じ tmp + os.replace 方式)。
    """
    data = _load(settings)
    data[_LOW_MEMORY_KEY] = enabled
    path = settings.app_config_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        # 差し替え失敗時は一時ファイルを残さず後始末してから送出する(data_dir にゴミを残さない。
        # PresetStore.save / write_selected と同形)。
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
