"""FastAPI アプリ本体。

ライフサイクルでロギング初期化・ディレクトリ準備を行い、各APIルーターを束ねる。
ComfyUIの起動はモデル/エンジン導入後に行うため、ここでは接続情報のみ保持する。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .api import engine, files, generate, health, llm, models, presets, system
from .config import get_settings
from .flipbook import cleanup_stale_workdirs
from .llm import shutdown_server
from .logging_setup import setup_logging
from .presets_seed import seed_default_presets

logger = logging.getLogger(__name__)

# Tauri(WebView2)および開発時Vite からのアクセスのみ許可する
_ALLOWED_ORIGINS = [
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://tauri.localhost",
    "https://tauri.localhost",
]

# 許可する Host ヘッダ(ホスト名のみ・ポートは除去して比較)。ローカル専用APIのため 127.0.0.1/localhost に
# 限定し、DNSリバインディング(攻撃者ドメインを127.0.0.1へ再束縛)経由の到達を遮断する。
# "testserver" は FastAPI TestClient の既定Hostで、実ネットワークからは到達不能のため許可しても悪用されない。
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "testserver"}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """起動時/終了時の処理。"""
    settings = get_settings()
    setup_logging(settings)
    settings.ensure_dirs()
    # 各画面の代表的な既定プリセットを初回起動時のみ投入する(任意機能)。
    # 投入失敗はアプリ起動を妨げない(警告ログに留める)。
    try:
        # 180件のファイル書込はブロッキングのためスレッドへ退避し、起動(イベントループ)を塞がない。
        await asyncio.to_thread(seed_default_presets, settings)
    except Exception:
        logger.exception("既定プリセットの投入中にエラーが発生しました")
    # 前回の異常終了で残ったパラパラ動画の一時作業ディレクトリ(cache/ics_flip_*)を掃除する。
    # 起動直後は assemble が実行中でないため安全に消せる。失敗は起動を妨げない。
    try:
        await asyncio.to_thread(cleanup_stale_workdirs, settings)
    except Exception:
        logger.exception("一時作業ディレクトリの掃除中にエラーが発生しました")
    logger.info("Image Creator Studio backend 起動 (data_dir=%s)", settings.data_dir)
    try:
        yield
    finally:
        # 終了時: セットアップタスクをキャンセルし、起動中のComfyUIプロセスを停止して
        # 子プロセス(ComfyUI/uv/pip)の孤児化(VRAM占有・ポート/ファイルロック残留)を防ぐ。
        try:
            await engine.get_bootstrapper().shutdown()
        except Exception:
            logger.exception("セットアップタスクの停止中にエラーが発生しました")
        try:
            # LLMランタイム(llama.cpp バイナリ)のDLが進行中なら停止する。
            await llm.get_runtime_installer().shutdown()
        except Exception:
            logger.exception("LLMランタイム導入タスクの停止中にエラーが発生しました")
        try:
            # 起動中の llama-server(プロンプト生成)を停止する。
            shutdown_server()
        except Exception:
            logger.exception("LLMサーバの停止中にエラーが発生しました")
        try:
            engine.get_process_manager().stop()
        except Exception:
            logger.exception("ComfyUIプロセスの停止中にエラーが発生しました")
        logger.info("backend を終了します")


def create_app() -> FastAPI:
    """FastAPIアプリを生成する。"""
    app = FastAPI(
        title="Image Creator Studio Backend",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Origin 検証で許可するオリジン。Tauri/開発フロントに加え、バックエンド自身の「真の同一オリジン」
    # (/docs の Try it out 等の同一オリジンPOST用)をスキーム+ホスト+ポートまで厳密一致で許可する。
    # 注意: Host検証用の _ALLOWED_HOSTS(testserver 含む)を Origin へ流用してはならない。testserver は
    # TestClient の Host としてのみ「実網から到達不能」で安全だが、Origin(=要求ページの掲載元)としては
    # 同一LANで単一ラベル名として詐称されうる(LLMNR/NBNS)。ホスト部一致で通すと外部ページからの
    # 副作用CSRFを許すため、ポートまで固定した完全一致にして testserver も localhost の他ポートの
    # 別ローカルWebアプリも遮断する。
    backend_port = get_settings().port
    allowed_origins = set(_ALLOWED_ORIGINS) | {
        f"http://127.0.0.1:{backend_port}",
        f"http://localhost:{backend_port}",
    }

    # ローカル専用APIの多層防御。CORSは「レスポンスの読み取り」しかブラウザ側で制限しないため、
    # (1) Host検証で DNSリバインディング(攻撃者ドメインを127.0.0.1へ再束縛)経由の到達を、
    # (2) Origin検証で外部Webページからのクロスオリジン副作用(GPUジョブ投入・ファイル書込・削除等)を
    # サーバ側で確実に遮断する。Originを持たない要求(非ブラウザ/一部の同一オリジンGET)は素通しする。
    @app.middleware("http")
    async def _local_guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        host = (request.headers.get("host") or "").split(":")[0]
        if host and host not in _ALLOWED_HOSTS:
            return JSONResponse(status_code=400, content={"detail": "不正なHostヘッダです。"})
        origin = request.headers.get("origin")
        if origin is not None and origin not in allowed_origins:
            return JSONResponse(
                status_code=403, content={"detail": "許可されていないオリジンからの要求です。"}
            )
        return await call_next(request)

    app.include_router(health.router)
    app.include_router(system.router)
    app.include_router(models.router)
    app.include_router(engine.router)
    app.include_router(generate.router)
    app.include_router(presets.router)
    app.include_router(llm.router)
    app.include_router(files.router)
    return app


app = create_app()
