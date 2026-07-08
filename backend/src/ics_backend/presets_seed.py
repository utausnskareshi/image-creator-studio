"""既定プリセットの初回投入。

同梱の presets_defaults.json(各画面の代表的なプリセット集)を初回起動時に PresetStore へ投入する。

方針:
- ユーザーが後から編集・削除・追加できる「通常プリセット」として投入する(読み取り専用ではない)。
- 投入済みマーカーで一度だけ実行する。これによりユーザーが削除した既定プリセットが
  再起動のたびに復活することを防ぐ(削除の尊重)。
- 読込・投入に失敗してもアプリ起動は止めない(任意機能のため警告ログのみ)。
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from importlib import resources
from pathlib import Path

from .config import Settings
from .presets import PresetStore

logger = logging.getLogger(__name__)

# 投入済みを示すマーカー(presets_dir 直下)。存在すれば再投入しない。
# 拡張子が .json ではないため PresetStore.list_presets() のグロブ対象にならない。
_MARKER_NAME = ".defaults_seeded"
_CATALOG_PACKAGE = "ics_backend"
_CATALOG_NAME = "presets_defaults.json"
# 既定プリセットの内容バージョン。内容を更新したらインクリメントし、既存環境でも再シード(更新)させる。
# v2: パラパラ動画(flipbook)を AnimateDiff 方式のプロンプト/パラメータへ全面刷新。
# v3: 画像生成(text2img)プリセットを30→100件へ拡張。
# v4: パラパラ動画(flipbook)プリセットの frames を上限16へクランプ(AnimateLCM学習長に整合)。
_DEFAULTS_VERSION = 4


def load_default_catalog() -> dict[str, list[dict[str, object]]]:
    """同梱の既定プリセットカタログ(kind -> プリセット定義の配列)を読み込んで検証する。

    JSON の構造(トップレベルが dict、各値がオブジェクトの配列)を実行時にも検証し、
    型注釈どおりの構造であることを保証してから返す。

    Raises:
        ValueError: 構造が不正(トップレベルが dict でない / 値が配列でない等)な場合。
        OSError: ファイル読込に失敗した場合。
    """
    text = (
        resources.files(_CATALOG_PACKAGE)
        .joinpath(_CATALOG_NAME)
        .read_text(encoding="utf-8")
    )
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("presets_defaults.json は kind→配列 のオブジェクトである必要があります")
    catalog: dict[str, list[dict[str, object]]] = {}
    for kind, items in raw.items():
        if not isinstance(kind, str) or not isinstance(items, list):
            raise ValueError(f"presets_defaults.json の項目 {kind!r} が不正です")
        cleaned: list[dict[str, object]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"presets_defaults.json の {kind!r} に非オブジェクト要素があります")
            cleaned.append(item)
        catalog[kind] = cleaned
    return catalog


def _read_seeded_version(marker: Path) -> int | None:
    """投入済みマーカーから既定プリセットのバージョンを読む。

    未投入なら None。旧形式("seeded")や数値でない内容は version 1 とみなす(=v2以降で再シード対象)。
    """
    if not marker.exists():
        return None
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return 1
    return int(text) if text.isdigit() else 1


def seed_default_presets(settings: Settings) -> int:
    """初回投入、または既定バージョン更新時の再シードを行い、投入件数を返す(最新版投入済みなら 0)。

    - 一覧は created_at 降順で表示されるため、カタログ内の並び順を保てるよう先頭ほど新しい時刻を割り当てる。
    - ID は kind とインデックスから決定的(default-<kind>-<index>)に生成するため、再シードでは既定プリセット
      のみ同IDで上書き更新され、ユーザーが作成した別IDのプリセットは保持される。
    - 削除尊重: 同一バージョン内では再投入しない(マーカー)。ただし _DEFAULTS_VERSION を上げた時は
      既定プリセットの更新(再シード)を優先し、削除済みの既定が復活しうる(内容刷新のための一度きりの動作)。
    """
    presets_dir = settings.presets_dir
    marker = presets_dir / _MARKER_NAME
    seeded_version = _read_seeded_version(marker)
    if seeded_version is not None and seeded_version >= _DEFAULTS_VERSION:
        return 0  # 最新版を投入済み(ユーザーの削除を尊重し再投入しない)
    is_update = seeded_version is not None

    try:
        catalog = load_default_catalog()
    except (OSError, ValueError) as exc:
        logger.warning("既定プリセットの読込に失敗しました: %s", exc)
        return 0

    presets_dir.mkdir(parents=True, exist_ok=True)
    # 投入"前"にマーカー(バージョン)を更新する。書込失敗時は投入を見送る(削除尊重を最優先)。
    try:
        marker.write_text(f"{_DEFAULTS_VERSION}\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("既定プリセット投入マーカーを更新できないため投入を見送ります: %s", exc)
        return 0

    store = PresetStore(settings)
    # 一覧は created_at 降順。既定群を十分過去(1日前)に固定し、以後のユーザー保存が
    # 常に上(新しい)へ来るようにする。index で既定群内の相対順序(カタログ順)を付ける。
    base = time.time() - 86400.0
    count = 0
    try:
        for kind, items in catalog.items():
            for index, item in enumerate(items):
                name = item.get("name")
                params = item.get("params")
                if not isinstance(name, str) or not isinstance(params, dict):
                    logger.warning("既定プリセットの要素が不正なためスキップします: kind=%s", kind)
                    continue
                # 先頭ほど created_at を大きく(新しく)して、一覧でカタログ順を保つ。
                store.save(name, kind, params, base - index, f"default-{kind}-{index}")
                count += 1
    except Exception as exc:
        # 途中失敗時はマーカーを元へ戻し、次回起動で再投入できるようにする
        # (新版のまま残すと部分投入が恒久化し、残りが二度と作成されない)。OSError だけでなく、
        # 不正な kind による PresetStore の InputValidationError(ValueError 派生)等も確実に戻す。
        if is_update and seeded_version is not None:
            with contextlib.suppress(OSError):
                marker.write_text(f"{seeded_version}\n", encoding="utf-8")
        else:
            with contextlib.suppress(OSError):
                marker.unlink(missing_ok=True)
        logger.warning("既定プリセットの投入が途中失敗したためマーカーを戻しました: %s", exc)
        raise

    action = "更新(再シード)" if is_update else "投入"
    logger.info("既定プリセットを%sしました: %d 件 (v%d)", action, count, _DEFAULTS_VERSION)
    return count
