"""ロギング初期化。

コンソールとローテーション付きファイルの双方へ出力する。
エラーは握りつぶさず、意味のあるメッセージとともに記録する方針を支える基盤。
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from .config import Settings

_LOG_FORMAT = "%(asctime)s [%(levelname)-7s] %(name)s: %(message)s"


def setup_logging(settings: Settings) -> None:
    """設定に従ってロギングを初期化する。

    Args:
        settings: アプリ設定。ログレベルと出力先ディレクトリを参照する。
    """
    settings.ensure_dirs()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)
    # 二重初期化時にハンドラが重複しないよう一旦クリアする
    root.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(console)

    # ファイルハンドラの生成失敗(権限不足/ディスク満杯等)で起動全体を止めないよう、
    # 失敗時はコンソール出力のみで継続する。
    try:
        log_file = settings.logs_dir / "backend.log"
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("ログファイルを開けないためコンソール出力のみで継続します: %s", exc)

    logging.getLogger(__name__).info("ロギング初期化完了 (level=%s)", settings.log_level)
