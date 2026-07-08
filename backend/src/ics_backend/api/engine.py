"""エンジン(ComfyUI)API。セットアップ(構築)とプロセス制御(起動/停止/状態)を提供する。"""

from __future__ import annotations

import asyncio
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..bootstrap import EngineBootstrapper
from ..comfy.client import ComfyClient
from ..comfy.process import ComfyNotInstalledError, ComfyProcessManager
from ..config import get_settings

router = APIRouter(prefix="/engine", tags=["engine"])


@lru_cache(maxsize=1)
def get_bootstrapper() -> EngineBootstrapper:
    """EngineBootstrapper のシングルトン(進捗状態を保持するため)。"""
    return EngineBootstrapper(get_settings())


@lru_cache(maxsize=1)
def get_process_manager() -> ComfyProcessManager:
    """ComfyProcessManager のシングルトン(プロセスハンドルを保持するため)。"""
    return ComfyProcessManager(get_settings())


@lru_cache(maxsize=1)
def get_client() -> ComfyClient:
    """ComfyClient のシングルトン。"""
    return ComfyClient(get_settings())


class EngineStatusOut(BaseModel):
    """エンジンの構築状態とセットアップ進捗。"""

    ready: bool
    state: str
    current_step: str | None
    completed_steps: list[str]
    error: str | None


class EngineRunningOut(BaseModel):
    """ComfyUIプロセスの稼働状態。"""

    process_alive: bool
    api_ready: bool


def _status_out(bootstrapper: EngineBootstrapper) -> EngineStatusOut:
    progress = bootstrapper.progress
    return EngineStatusOut(
        ready=bootstrapper.is_ready(),
        state=progress.state.value,
        current_step=progress.current_step.value if progress.current_step else None,
        completed_steps=[step.value for step in progress.completed_steps],
        error=progress.error,
    )


@router.get("/status", response_model=EngineStatusOut)
async def engine_status() -> EngineStatusOut:
    """エンジンの構築状態を返す。"""
    return _status_out(get_bootstrapper())


@router.post("/setup", response_model=EngineStatusOut)
async def engine_setup() -> EngineStatusOut:
    """エンジンのセットアップ(構築)を非同期で開始する(稼働中は409)。"""
    # ComfyUI 稼働中のセットアップは venv の削除/再作成や稼働中venvへの pip install を伴い、
    # Windows のファイルロックで失敗したり稼働中プロセスを壊す。生成投入の 409 と同様に、
    # 稼働中は拒否して先に停止を促す。
    if get_process_manager().is_running:
        raise HTTPException(
            status_code=409,
            detail="エンジンの稼働中はセットアップできません。先に『停止』してください。",
        )
    bootstrapper = get_bootstrapper()
    bootstrapper.start()
    return _status_out(bootstrapper)


@router.post("/start")
async def engine_start() -> dict[str, str]:
    """ComfyUIプロセスを起動する(未セットアップなら409)。

    start() は Popen・複数 mkdir・InsightFace モデルの同期コピー等のブロッキング処理を含むため、
    単一イベントループを塞がないよう別スレッドで実行する(起動中も状態ポーリングを応答させる)。
    """
    try:
        await asyncio.to_thread(get_process_manager().start)
    except ComfyNotInstalledError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "starting"}


@router.post("/stop")
async def engine_stop() -> dict[str, str]:
    """ComfyUIプロセスを停止する。

    stop() は wait(timeout=10) 等のブロッキングを含むため、別スレッドで実行してイベントループを
    塞がないようにする(停止に手間取っても他のAPI応答を止めない)。
    """
    await asyncio.to_thread(get_process_manager().stop)
    return {"status": "stopped"}


@router.get("/running", response_model=EngineRunningOut)
async def engine_running() -> EngineRunningOut:
    """ComfyUIプロセスの生存とAPI応答可否を返す。"""
    process_alive = get_process_manager().is_running
    # プロセス未起動時は ComfyUI への ping は不要(必ず未応答)。未起動でも毎回 ping すると
    # 接続タイムアウト待ちで本APIが数秒かかり、フロントのポーリング間隔を超えて状態更新が
    # 滞る(設定画面が「読み込み中…」のまま固定になる等)ため、短絡して即時に返す。
    api_ready = await get_client().is_alive() if process_alive else False
    return EngineRunningOut(process_alive=process_alive, api_ready=api_ready)
