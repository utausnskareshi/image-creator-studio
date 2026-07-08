"""生成物(画像/動画)ファイル管理API。

出力フォルダ(settings.outputs_dir = data_dir/outputs)配下の生成物を列挙・配信・削除する。
ComfyUI を経由せず backend から直接ディスクを読むため、エンジン停止中でも閲覧できる。
すべての操作を outputs_dir 配下に限定し、パストラバーサルを防ぐ。
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/files", tags=["files"])

# 一覧・配信の対象とする拡張子と、その MIME。
_IMAGE_EXTS = {".png", ".apng", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
_VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov"}
_MEDIA_TYPES = {
    ".png": "image/png",
    ".apng": "image/apng",  # パラパラ動画のAPNG出力(<img>で表示)
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
}


class FileItem(BaseModel):
    """出力フォルダ内の1ファイル。"""

    filename: str
    subfolder: str
    kind: str  # "image" | "video"
    size_bytes: int
    modified: float  # 最終更新時刻(epoch秒)


class FileList(BaseModel):
    """出力ファイル一覧と出力フォルダの絶対パス。"""

    directory: str
    files: list[FileItem]


def _kind_for(name: str) -> str | None:
    """拡張子から画像/動画種別を判定する(対象外は None)。"""
    suffix = Path(name).suffix.lower()
    if suffix in _IMAGE_EXTS:
        return "image"
    if suffix in _VIDEO_EXTS:
        return "video"
    return None


def _resolve_within(base: Path, subfolder: str, filename: str) -> Path:
    """outputs_dir 配下の安全なファイルパスを解決する(パストラバーサル防止)。

    filename にパス区切りを含めることは許さず、最終解決パスが base 配下にあることを保証する。
    """
    if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="不正なファイル名です")
    # subfolder も早期検証する(最終的な relative_to に加えた多層防御)。
    if subfolder and (
        Path(subfolder).is_absolute()
        or ":" in subfolder
        or subfolder.startswith(("/", "\\"))
        or ".." in Path(subfolder).parts
    ):
        raise HTTPException(status_code=400, detail="不正なサブフォルダです")
    base_resolved = base.resolve()
    try:
        # resolve も含めて捕捉する(NUL等の不正文字は ValueError を送出するため 400 に正規化)。
        candidate = (base_resolved / subfolder / filename).resolve()
        candidate.relative_to(base_resolved)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail="不正なファイルパスです") from exc
    return candidate


@router.get("", response_model=FileList)
def list_files() -> FileList:
    """出力フォルダ内の画像/動画を新しい順に列挙する。"""
    settings = get_settings()
    base = settings.outputs_dir
    base.mkdir(parents=True, exist_ok=True)
    base_resolved = base.resolve()

    items: list[FileItem] = []
    seen: set[Path] = set()
    for path in base_resolved.rglob("*"):
        kind = _kind_for(path.name)
        if kind is None:
            continue
        try:
            # シンボリックリンク自体や、リンク経由で base 外を指すエントリは除外する。
            # 解決後パスが base 配下にあることを確認してから採用する(外部の漏洩防止)。
            if path.is_symlink() or not path.is_file():
                continue
            resolved = path.resolve()
            rel_parent = resolved.parent.relative_to(base_resolved)
            stat = resolved.stat()
        except (OSError, ValueError):
            # 読み取り不可・base外(シンボリックリンク等)は一覧から除外する。
            continue
        # dir-symlink 経由と実パス経由で同一実ファイルが二重列挙されるのを防ぐ。
        if resolved in seen:
            continue
        seen.add(resolved)
        subfolder = "" if rel_parent == Path(".") else rel_parent.as_posix()
        items.append(
            FileItem(
                filename=resolved.name,
                subfolder=subfolder,
                kind=kind,
                size_bytes=stat.st_size,
                modified=stat.st_mtime,
            )
        )

    items.sort(key=lambda it: it.modified, reverse=True)
    return FileList(directory=str(base_resolved), files=items)


@router.get("/content")
def file_content(filename: str, subfolder: str = "") -> FileResponse:
    """出力フォルダ内のファイルを配信する(ComfyUI非依存・エンジン停止中でも可)。"""
    settings = get_settings()
    path = _resolve_within(settings.outputs_dir, subfolder, filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="ファイルが見つかりません")
    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    # インライン表示(<img>/<video>)が目的のため attachment 化しない。
    return FileResponse(path, media_type=media_type, content_disposition_type="inline")


@router.delete("")
def delete_file(filename: str, subfolder: str = "") -> dict[str, str]:
    """出力フォルダ内のファイルを削除する。"""
    settings = get_settings()
    path = _resolve_within(settings.outputs_dir, subfolder, filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="ファイルが見つかりません")
    try:
        path.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"削除に失敗しました: {exc}") from exc
    logger.info("出力ファイルを削除しました: %s", path.name)
    return {"status": "deleted"}
