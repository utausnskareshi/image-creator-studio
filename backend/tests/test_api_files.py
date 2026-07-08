"""api/files.py のAPI層テスト(TestClient)。

/files/content(GET)と /files(DELETE)について、_resolve_within の
パストラバーサル防御(filename の "."/".."/パス区切り、subfolder の絶対パス/".."/
ドライブレター)が 400 を返すこと、存在しないファイルが 404 を返すことを検証する。

outputs_dir は monkeypatch で get_settings を差し替え、tmp_path 配下へ向ける
(実データを汚染しない)。create_app() の lifespan は with を使わないため起動せず、
seed_default_presets 等の副作用も発生しない。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ics_backend.app import create_app
from ics_backend.config import Settings


def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """outputs_dir を tmp_path 配下へ向けた TestClient を返す。"""
    settings = Settings(data_dir=tmp_path)
    # api/files.py 内で直接呼ばれる get_settings を差し替える。
    monkeypatch.setattr("ics_backend.api.files.get_settings", lambda: settings)
    # 出力フォルダを作成しておく(存在しても害はない)。
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    return TestClient(create_app())


# --- GET /files/content: 不正なパラメータは 400 ---


@pytest.mark.parametrize("bad_filename", ["..", ".", "a/b", "a\\b"])
def test_content_bad_filename_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_filename: str
) -> None:
    """filename に "."/".."/パス区切りを与えると 400(パストラバーサル防止)。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.get("/files/content", params={"filename": bad_filename})
    assert resp.status_code == 400


def test_content_absolute_filename_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """絶対パス(区切り文字を含む)を filename に与えると 400。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.get("/files/content", params={"filename": "C:\\Windows\\system.ini"})
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "bad_subfolder",
    ["..", "a/../b", "/etc", "\\\\srv\\share", "C:\\Windows", "D:/x"],
)
def test_content_bad_subfolder_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_subfolder: str
) -> None:
    """subfolder に絶対パス/".."/ドライブレターを与えると 400。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.get(
        "/files/content",
        params={"filename": "a.png", "subfolder": bad_subfolder},
    )
    assert resp.status_code == 400


def test_content_missing_file_returns_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """パスは正当だが存在しないファイルは 404。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.get("/files/content", params={"filename": "not-exist.png"})
    assert resp.status_code == 404


def test_content_existing_file_returns_200(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """outputs_dir 配下の実ファイルは 200 で配信される(正常系)。"""
    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr("ics_backend.api.files.get_settings", lambda: settings)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    (settings.outputs_dir / "ok.png").write_bytes(b"\x89PNG\r\n")
    client = TestClient(create_app())
    resp = client.get("/files/content", params={"filename": "ok.png"})
    assert resp.status_code == 200


# --- DELETE /files: 不正なパラメータは 400 ---


@pytest.mark.parametrize("bad_filename", ["..", ".", "a/b", "a\\b"])
def test_delete_bad_filename_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_filename: str
) -> None:
    """filename に "."/".."/パス区切りを与えると 400。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.delete("/files", params={"filename": bad_filename})
    assert resp.status_code == 400


def test_delete_absolute_filename_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """絶対パス(区切り文字を含む)を filename に与えると 400。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.delete("/files", params={"filename": "C:\\Windows\\system.ini"})
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "bad_subfolder",
    ["..", "a/../b", "/etc", "\\\\srv\\share", "C:\\Windows", "D:/x"],
)
def test_delete_bad_subfolder_returns_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_subfolder: str
) -> None:
    """subfolder に絶対パス/".."/ドライブレターを与えると 400。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.delete(
        "/files",
        params={"filename": "a.png", "subfolder": bad_subfolder},
    )
    assert resp.status_code == 400


def test_delete_missing_file_returns_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """パスは正当だが存在しないファイルは 404。"""
    client = _client(monkeypatch, tmp_path)
    resp = client.delete("/files", params={"filename": "not-exist.png"})
    assert resp.status_code == 404


# --- GET /files(一覧): メディア絞り込み・新着順・subfolder/kind ---


def test_list_files_returns_media_sorted_newest_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """一覧は画像/動画のみを新着順に返し、subfolder/kind/directory を正しく設定する。

    - 非メディア(.txt)は除外される。
    - ルート直下は subfolder="" 、ネストは posix 形式の subfolder になる。
    - modified(mtime)降順で並ぶ。
    """
    import os

    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr("ics_backend.api.files.get_settings", lambda: settings)
    out = settings.outputs_dir
    (out / "sub").mkdir(parents=True, exist_ok=True)

    old_img = out / "old.png"
    new_vid = out / "sub" / "new.mp4"
    note = out / "note.txt"  # 非メディアは除外される想定
    old_img.write_bytes(b"\x89PNG\r\n")
    new_vid.write_bytes(b"\x00\x00\x00\x18ftyp")
    note.write_text("not media", encoding="utf-8")

    # mtime を明示して並び順を決定的にする(new_vid の方が新しい)。
    os.utime(old_img, (1000, 1000))
    os.utime(new_vid, (2000, 2000))

    client = TestClient(create_app())
    resp = client.get("/files")
    assert resp.status_code == 200
    body = resp.json()

    assert body["directory"] == str(out.resolve())
    files = body["files"]
    # メディア2件のみ(.txt は除外)・新着順(new.mp4 が先頭)。
    assert [f["filename"] for f in files] == ["new.mp4", "old.png"]
    new_item, old_item = files
    assert new_item["kind"] == "video"
    assert new_item["subfolder"] == "sub"
    assert old_item["kind"] == "image"
    assert old_item["subfolder"] == ""
