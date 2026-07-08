"""プロンプト生成用ローカルLLMのAPI。

状態取得・使用モデル選択・日本語→英語プロンプト生成を提供する。
モデルのダウンロード/削除は既存のモデル管理API(/models, type=prompt_llm)を流用する。
"""

from __future__ import annotations

import asyncio
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import get_settings
from ..llm import (
    KIND_GUIDES,
    LlmError,
    generate_prompt,
    llm_entries,
    model_path,
    runtime_available,
    selected_entry,
    write_selected,
)
from ..llm_runtime import LlmRuntimeInstaller
from ..models.registry import get_entry
from ..models.types import ModelType

router = APIRouter(prefix="/llm", tags=["llm"])


@lru_cache(maxsize=1)
def get_runtime_installer() -> LlmRuntimeInstaller:
    """ランタイム導入インストーラのシングルトン(導入状態を保持するため)。"""
    return LlmRuntimeInstaller(get_settings())


class LlmModelOut(BaseModel):
    """LLMモデル1件の状態。"""

    id: str
    name: str
    size_mb: int
    installed: bool
    selected: bool


class LlmStatusOut(BaseModel):
    """プロンプト生成LLMの全体状態。"""

    runtime_available: bool  # llama.cpp(CPU)ランタイムが利用可能か
    runtime_state: str  # absent / installing / available / error
    runtime_error: str | None  # ランタイム導入の直近エラー
    ready: bool  # ランタイムあり かつ 使用モデルが導入済み(=各画面のボタン活性条件)
    selected: str | None  # 実際に使用するモデルID
    models: list[LlmModelOut]


class SelectIn(BaseModel):
    """使用モデル選択リクエスト。"""

    id: str


class GenerateIn(BaseModel):
    """プロンプト生成リクエスト。"""

    kind: str  # 画面種別(text2img/img2img/pose/face/inpaint/i2v/flipbook)
    text: str  # 入力テキスト(compose/translate=日本語、refine=既存の英語プロンプト)
    mode: str = "compose"  # compose(生成) / translate(翻訳のみ) / refine(言い換え)
    # 選択中モデルの族(SDXL/FLUX.1/Z-Image/SD1.5 等)。compose で「自然文 vs タグ列」と
    # negative の要否を切り替えるために使う(未指定=タグ列＝SDXL/SD1.5 既定)。
    family: str = ""


class GenerateOut(BaseModel):
    """生成結果(英語)。"""

    prompt: str
    negative_prompt: str


def _build_status() -> LlmStatusOut:
    settings = get_settings()
    selected = selected_entry(settings)
    runtime = runtime_available(settings)
    installer = get_runtime_installer()
    models = [
        LlmModelOut(
            id=entry.id,
            name=entry.name,
            size_mb=entry.files[0].size_mb if entry.files else 0,
            installed=model_path(settings, entry).exists(),
            selected=selected is not None and selected.id == entry.id,
        )
        for entry in llm_entries()
    ]
    return LlmStatusOut(
        runtime_available=runtime,
        runtime_state=installer.state.value,
        runtime_error=installer.error,
        ready=runtime and selected is not None,
        selected=selected.id if selected else None,
        models=models,
    )


@router.get("/status", response_model=LlmStatusOut)
async def llm_status() -> LlmStatusOut:
    """LLMの導入/選択/ランタイム状態を返す。"""
    return _build_status()


@router.post("/select", response_model=LlmStatusOut)
async def llm_select(body: SelectIn) -> LlmStatusOut:
    """使用するLLMモデルを選択して永続化する。"""
    entry = get_entry(body.id)
    if entry is None or entry.type is not ModelType.prompt_llm:
        raise HTTPException(status_code=404, detail=f"未知のLLMモデルです: {body.id}")
    write_selected(get_settings(), body.id)
    return _build_status()


@router.post("/generate-prompt", response_model=GenerateOut)
async def llm_generate_prompt(body: GenerateIn) -> GenerateOut:
    """日本語テキストから、画面に適した英語の prompt/negative_prompt を生成する。"""
    if body.mode not in {"compose", "translate", "refine"}:
        raise HTTPException(status_code=400, detail=f"未対応のモードです: {body.mode}")
    # kind は compose(画面別チューニング)でのみ必須。translate/refine は kind 非依存。
    if body.mode == "compose" and body.kind not in KIND_GUIDES:
        raise HTTPException(status_code=400, detail=f"未対応の画面種別です: {body.kind}")
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="日本語のテキストを入力してください。")
    settings = get_settings()
    if not runtime_available(settings):
        raise HTTPException(status_code=409, detail="ローカルLLMランタイムが未導入です。")
    if selected_entry(settings) is None:
        raise HTTPException(
            status_code=409,
            detail="使用するローカルLLMが導入/選択されていません。設定でダウンロードしてください。",
        )
    # CPU推論はブロッキングのため別スレッドで実行し、イベントループを塞がない。
    try:
        result = await asyncio.to_thread(
            generate_prompt, settings, body.kind, text, body.mode, body.family
        )
    except LlmError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return GenerateOut(prompt=result["prompt"], negative_prompt=result["negative_prompt"])


@router.post("/install-runtime", response_model=LlmStatusOut)
async def llm_install_runtime() -> LlmStatusOut:
    """LLMランタイム(llama.cpp・CPU)の導入を非同期で開始する。"""
    get_runtime_installer().start()
    return _build_status()
