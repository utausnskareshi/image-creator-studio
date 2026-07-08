"""アーカイブ(zip)の安全な展開ユーティリティ。"""

from __future__ import annotations

import zipfile
from pathlib import Path


def safe_extractall(archive: zipfile.ZipFile, dest_dir: Path) -> None:
    """zipを安全に展開する(path traversal対策)。

    各エントリの展開先が dest_dir 配下に収まることを検証してから展開する。
    信頼できない第三者アーカイブでも data_dir 外へ書き込ませない。

    Raises:
        ValueError: dest_dir の外へ展開しようとするエントリを検出した場合。
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    for member in archive.namelist():
        target = (dest_dir / member).resolve()
        if target != dest_root and not target.is_relative_to(dest_root):
            raise ValueError(f"不正なzipエントリを検出しました(path traversal): {member}")
    archive.extractall(dest_dir)
