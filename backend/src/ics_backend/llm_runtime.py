"""プロンプト生成用ローカルLLMランタイム(公式 llama.cpp バイナリ)の DL/配置。

公式 llama.cpp の Windows CPU ビルド(ランタイムでISA自動選択)を data_dir 配下へ
ダウンロード・展開する。実行時に最適なISAを選ぶため、AVX-512 非対応CPUを含む
どの x64 CPU でも動作する。すべて data_dir 配下に置き、アンインストールで完全削除できる。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import zipfile
from enum import StrEnum
from pathlib import Path

import httpx

from .config import Settings
from .llm import runtime_available
from .util.archive import safe_extractall
from .util.download import download_with_resume

logger = logging.getLogger(__name__)

# 固定バージョン(再現性のため)。更新時は URL とともに見直す。
LLAMACPP_VERSION = "b9837"
_ZIP_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMACPP_VERSION}/"
    f"llama-{LLAMACPP_VERSION}-bin-win-cpu-x64.zip"
)


class RuntimeState(StrEnum):
    """ランタイムの導入状態。"""

    absent = "absent"  # 未導入
    installing = "installing"  # 導入中
    available = "available"  # 利用可能(バイナリ配置済み)
    error = "error"  # 直近の導入が失敗


class LlmRuntimeInstaller:
    """公式 llama.cpp CPU バイナリを data_dir 配下へ非同期に導入する。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._task: asyncio.Task[None] | None = None
        self._error: str | None = None

    @property
    def state(self) -> RuntimeState:
        if runtime_available(self._settings):
            return RuntimeState.available
        if self._task is not None and not self._task.done():
            return RuntimeState.installing
        if self._error is not None:
            return RuntimeState.error
        return RuntimeState.absent

    @property
    def error(self) -> str | None:
        # 利用可能になったら直近の失敗理由は残さない(available と古いエラーの混在を防ぐ)。
        if runtime_available(self._settings):
            return None
        return self._error

    def start(self) -> RuntimeState:
        """導入を非同期で開始する(導入済み/実行中なら現状態を返す)。"""
        if runtime_available(self._settings):
            return RuntimeState.available
        if self._task is not None and not self._task.done():
            return RuntimeState.installing
        self._error = None
        self._task = asyncio.create_task(self._run())
        return RuntimeState.installing

    async def _run(self) -> None:
        try:
            dest_dir = self._settings.llamacpp_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            self._settings.cache_dir.mkdir(parents=True, exist_ok=True)
            zip_path = self._settings.cache_dir / f"llamacpp-{LLAMACPP_VERSION}.zip"
            logger.info("LLMランタイムを取得します: %s", _ZIP_URL)
            timeout = httpx.Timeout(30.0, read=60.0)
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                await download_with_resume(client, _ZIP_URL, zip_path)
            await asyncio.to_thread(self._extract, zip_path, dest_dir)
            zip_path.unlink(missing_ok=True)
            logger.info("LLMランタイム(llama.cpp %s)を配置しました", LLAMACPP_VERSION)
        except Exception as exc:  # 失敗は状態に記録(握りつぶさない)
            self._error = str(exc)
            logger.exception("LLMランタイムの導入に失敗しました")

    @staticmethod
    def _extract(zip_path: Path, dest_dir: Path) -> None:
        # 一時ディレクトリへ展開してから配置先へ入れ替える。配置先へ直接展開すると、途中失敗
        # (ディスクフル/ウイルス対策のロック等)で llama-server.exe だけ展開済み・依存DLL未展開の
        # 「壊れた available」状態(runtime_available は exe の存在のみ確認)が残り、start() が
        # 先頭の available チェックで再導入を拒否して修復不能になるため。展開成功後にのみ差し替える。
        staging = dest_dir.parent / f"{dest_dir.name}.staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path) as archive:
                safe_extractall(archive, staging)
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            staging.replace(dest_dir)  # 原子的 rename(同一ボリューム内の兄弟ディレクトリ)
        finally:
            # 展開失敗時は不完全な staging を残さない(成功時は rename 済みで存在しない)。
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    async def shutdown(self) -> None:
        """進行中の導入タスクをキャンセルして回収する(アプリ終了時)。

        ダウンロードは httpx の非同期I/Oのみで子プロセスを持たないため、タスクの
        キャンセルだけで安全に中断できる(.part は次回再開に再利用される)。
        """
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
