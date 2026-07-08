"""モデル管理API。カタログ一覧・インストール/アンインストール・進捗・ディスク使用量を提供する。"""

from __future__ import annotations

import asyncio
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import get_settings
from ..llm import block_server_for, unblock_server_for
from ..models.manager import DownloadProgress, ModelManager
from ..models.registry import get_entry, load_catalog
from ..models.types import ModelEntry, ModelType

router = APIRouter(prefix="/models", tags=["models"])


@lru_cache(maxsize=1)
def get_manager() -> ModelManager:
    """ModelManager のシングルトン(進捗状態を保持するため)。"""
    return ModelManager(get_settings())


class ModelStatusOut(BaseModel):
    """カタログ1件＋実機での状態(インストール有無・VRAM適合)。"""

    id: str
    name: str
    type: ModelType
    family: str
    description: str
    license: str
    commercial_use: bool
    vram_min_mib: int
    quant: str | None
    recommended: bool
    verified: bool
    size_mb: int
    installed: bool
    fits_vram: bool
    # ComfyUIで参照する主ファイル名(checkpoint選択等に使用)
    primary_file: str | None


class ProgressOut(BaseModel):
    """ダウンロード進捗。"""

    model_id: str
    state: str
    downloaded_bytes: int
    total_bytes: int
    current_file: str
    error: str | None


class DiskUsageOut(BaseModel):
    """インストール済みモデルのディスク使用量。"""

    installed_count: int
    used_mb: int


def _to_status(entry: ModelEntry, mgr: ModelManager) -> ModelStatusOut:
    return ModelStatusOut(
        id=entry.id,
        name=entry.name,
        type=entry.type,
        family=entry.family,
        description=entry.description,
        license=entry.license,
        commercial_use=entry.commercial_use,
        vram_min_mib=entry.vram_min_mib,
        quant=entry.quant,
        recommended=entry.recommended,
        verified=entry.verified,
        size_mb=mgr.declared_size_mb(entry),
        installed=mgr.is_installed(entry),
        fits_vram=mgr.fits_vram(entry),
        primary_file=entry.files[0].filename if entry.files else None,
    )


def _to_progress(progress: DownloadProgress) -> ProgressOut:
    return ProgressOut(
        model_id=progress.model_id,
        state=progress.state.value,
        downloaded_bytes=progress.downloaded_bytes,
        total_bytes=progress.total_bytes,
        current_file=progress.current_file,
        error=progress.error,
    )


@router.get("", response_model=list[ModelStatusOut])
async def list_models() -> list[ModelStatusOut]:
    """カタログ全件を実機状態付きで返す。

    各件の状態算出は fits_vram(NVML)＋is_installed(ファイルstat) を伴う同期I/Oで、
    カタログ全件ぶんをイベントループ上で直接回すとループを塞ぐ。この一覧はフロントが
    数秒間隔でポーリングし、かつ複数DL中はディスクI/Oが重くなるため、塞ぐと同時に走る
    進捗ポーリング(/models/{id}/progress)がタイムアウトし、DL継続中でも表示が「ダウンロード」
    ボタンへ戻ってしまう。全件の状態算出を別スレッドへ退避してループを塞がない。
    """
    mgr = get_manager()
    return await asyncio.to_thread(lambda: [_to_status(entry, mgr) for entry in load_catalog()])


@router.get("/downloads", response_model=list[ProgressOut])
async def active_downloads() -> list[ProgressOut]:
    """進行中(待機/DL中/失敗)のダウンロード進捗一覧を返す(画面復帰時の状態復元用)。"""
    return [_to_progress(p) for p in get_manager().active_jobs()]


@router.post("/{model_id}/install", response_model=ProgressOut)
async def install_model(model_id: str) -> ProgressOut:
    """モデルのダウンロードを非同期で開始する。"""
    entry = get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"未知のモデルです: {model_id}")
    return _to_progress(get_manager().start_install(entry))


@router.post("/{model_id}/uninstall")
async def uninstall_model(model_id: str) -> dict[str, str]:
    """モデルの全ファイルを削除する(DL進行中は 409、ファイル使用中の失敗は 500)。"""
    entry = get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"未知のモデルです: {model_id}")
    mgr = get_manager()
    # DL進行中の削除はファイル復活・共有キャッシュ破壊を招くため拒否する(UIは導線を隠すが多重防御)。
    if mgr.is_downloading(model_id):
        raise HTTPException(
            status_code=409,
            detail="ダウンロード中のため削除できません。完了または中止後に再度お試しください。",
        )
    # begin/end_uninstall はイベントループ側で実行し、削除中の同一モデル install 起動を拒否する
    # (進捗/タスクの掃除と skip_cache 判定もここで原子的に確定)。スレッド側 uninstall は純粋な削除のみ。
    # 409チェックの直後(await を挟まず)にマークを立てる。後続の await(LLM停止等)の間に同一モデルの
    # /install が受理されると、新規DLタスクがオーファン化し削除済みファイルが復活するため。
    protected_subdirs = mgr.begin_uninstall(model_id)
    is_llm = entry.type is ModelType.prompt_llm
    try:
        # prompt_llm(GGUF)は llama-server が mmap で開いたまま最長10分常駐しうる。自アプリ自身の
        # ファイルロックで削除が 500 になるため、削除前に「当該モデルを読込中の」サーバを停止し、
        # かつ起動禁止にする。単なる停止だけだと、停止後・削除前の隙に並行プロンプト生成が同一モデルの
        # サーバを再起動し GGUF を掴んで削除を失敗させうる(別モデル稼働中のサーバは止めない)。
        if is_llm:
            await asyncio.to_thread(block_server_for, model_id)
        # rmtree/unlink はブロッキングのためスレッドへ退避し、イベントループを塞がない。
        await asyncio.to_thread(mgr.uninstall, entry, protected_subdirs=protected_subdirs)
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"削除に失敗しました(ファイル使用中の可能性): {exc}"
        ) from exc
    finally:
        # end_uninstall は await を挟まない純粋な set.discard のため、まず先に呼ぶ。後段の await が
        # リクエストの多重キャンセル(クライアント切断＋アプリ終了等)で CancelledError を再送出すると、
        # await より後ろの同期処理はスキップされる。end_uninstall を await 後に置くと _uninstalling が
        # 解除されず、当該モデルが恒久的に再インストール不可(常に「アンインストール処理中です」)になる。
        mgr.end_uninstall(model_id)
        # 起動禁止の解除も _server_lock を取るため(停止処理と競合すると最長10秒待つ)スレッドへ退避する。
        # await がキャンセルされても unblock は to_thread 側で完走し _blocked_models は解除される。
        if is_llm:
            await asyncio.to_thread(unblock_server_for, model_id)
    return {"status": "ok"}


@router.get("/{model_id}/progress", response_model=ProgressOut)
async def model_progress(model_id: str) -> ProgressOut:
    """ダウンロード進捗を返す。"""
    progress = get_manager().progress_of(model_id)
    if progress is None:
        raise HTTPException(status_code=404, detail="進捗情報がありません")
    return _to_progress(progress)


def _compute_disk_usage() -> DiskUsageOut:
    """インストール済みモデルのディスク使用量を集計する(rglob/stat のブロッキングI/O)。"""
    mgr = get_manager()
    installed = [entry for entry in load_catalog() if mgr.is_installed(entry)]
    used_mb = sum(mgr.disk_size_bytes(entry) for entry in installed) // (1024 * 1024)
    return DiskUsageOut(installed_count=len(installed), used_mb=used_mb)


@router.get("/disk/usage", response_model=DiskUsageOut)
async def disk_usage() -> DiskUsageOut:
    """インストール済みモデルのディスク使用量を返す(rglob 走査はスレッドへ退避)。"""
    return await asyncio.to_thread(_compute_disk_usage)
