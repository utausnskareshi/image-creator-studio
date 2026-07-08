"""zipアーカイブの安全展開ユーティリティ(safe_extractall)の単体テスト。

ネットワーク非依存。zipfile でtmp上にzipを組み立て、
path traversal 対策(dest_dir 配下への封じ込め)を検証する。Windows前提。
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

from ics_backend.util.archive import safe_extractall


def _build_zip(zip_path: Path, members: list[tuple[str, bytes]]) -> None:
    """指定メンバー名でzipを組み立てる補助。

    ZipInfo を直接指定することで、"../evil.txt" のような
    通常のAPIでは作りにくい不正なメンバー名も自由に書き込める。
    """
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, data in members:
            info = zipfile.ZipInfo(name)
            z.writestr(info, data)


def test_extracts_valid_members(tmp_path: Path) -> None:
    """正常メンバーが dest 配下(サブディレクトリ含む)へ展開されること。"""
    zip_path = tmp_path / "valid.zip"
    _build_zip(
        zip_path,
        [("a.txt", b"alpha"), ("sub/b.txt", b"bravo")],
    )
    dest = tmp_path / "dest"

    with zipfile.ZipFile(zip_path) as z:
        safe_extractall(z, dest)

    assert (dest / "a.txt").read_bytes() == b"alpha"
    assert (dest / "sub" / "b.txt").read_bytes() == b"bravo"


def test_rejects_parent_traversal(tmp_path: Path) -> None:
    """"../evil.txt" を含むzipは ValueError(path traversal)で拒否されること。"""
    zip_path = tmp_path / "evil.zip"
    _build_zip(
        zip_path,
        [("a.txt", b"alpha"), ("../evil.txt", b"pwned")],
    )
    dest = tmp_path / "dest"

    with zipfile.ZipFile(zip_path) as z, pytest.raises(ValueError):
        safe_extractall(z, dest)

    # dest の親(tmp_path)側へファイルが漏れていないこと。
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="ドライブ絶対パスの解釈はWindows前提")
def test_rejects_drive_absolute_member_windows(tmp_path: Path) -> None:
    """ドライブ絶対パス("C:\\Windows\\...")のメンバーは dest 外検出で ValueError となること。

    注: zipfile は zip「読取時」(_RealGetContents→ZipInfo.__init__ の _sanitize_filename)に os.sep を
    スラッシュへ正規化する。このため、攻撃者が他ツールで作りバックスラッシュ相対名 "..\\evil.txt" を
    中央ディレクトリへ直接埋め込んだ zip でも namelist は "../evil.txt" を返し、既存の
    test_rejects_parent_traversal と同一経路になる(バックスラッシュのまま検証層へ届くことはない)。
    一方ドライブ付きの名前は "C:/Windows/..." として残り、(dest_dir / member) の解決で
    ドライブルート起点(dest 外)になるため、この拒否経路をここで固定する。検証を文字列ベース
    (".." 判定のみ)へ変える将来の回帰では、この絶対パスケースが素通りして本テストが失敗する。
    """
    zip_path = tmp_path / "evil_drive.zip"
    _build_zip(zip_path, [("a.txt", b"alpha"), ("C:\\Windows\\System32\\evil.txt", b"pwned")])
    dest = tmp_path / "dest"

    with zipfile.ZipFile(zip_path) as z, pytest.raises(ValueError):
        safe_extractall(z, dest)


def test_rejects_absolute_member(tmp_path: Path) -> None:
    """絶対パス相当メンバー("/abs/x")は dest 外検出で ValueError となること。

    Windows では "/abs/x" は現ドライブのルート起点に解決されるため、
    dest_dir 配下には収まらず拒否される。
    """
    zip_path = tmp_path / "abs.zip"
    _build_zip(
        zip_path,
        [("a.txt", b"alpha"), ("/abs/x", b"pwned")],
    )
    dest = tmp_path / "dest"

    with zipfile.ZipFile(zip_path) as z, pytest.raises(ValueError):
        safe_extractall(z, dest)
