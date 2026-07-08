"""画像生成API。text2img/img2img 等の投入・結果取得・画像中継を提供する。

入力検証失敗は 422、別ジョブ実行中は 409、ComfyUI未接続は 503、その他のComfyUI通信失敗は 502
を返す(ドメイン例外 InputValidationError / EngineBusyError を HTTP ステータスへマップする)。
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import posixpath
from collections.abc import Awaitable
from functools import lru_cache

import httpx
from fastapi import APIRouter, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel

from ..animate import FlipbookGenParams
from ..comfy.client import ComfyClient
from ..config import get_settings
from ..errors import EngineBusyError, InputValidationError
from ..face import FaceParams
from ..flipbook import FlipbookAssembleIn, FlipbookError, assemble
from ..generation import GenerationParams, GenerationResult, GenerationService
from ..inpaint import InpaintParams
from ..pose import PoseParams
from ..upscale import UpscaleParams
from ..video import VideoParams
from ..zimage import ZImageParams

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/generate", tags=["generate"])


@lru_cache(maxsize=1)
def get_service() -> GenerationService:
    """GenerationService のシングルトン。"""
    settings = get_settings()
    # 生成投入・モデル検証に時間がかかる場合に備え、タイムアウトを長めにする
    return GenerationService(settings, ComfyClient(settings, timeout=60.0))


# 拡張子→MIMEの明示マップ(OSのレジストリに依存せず動画も確実に配信する)
_MEDIA_TYPES = {
    ".png": "image/png",
    ".apng": "image/apng",  # APNG: <img>で表示するため明示(mimetypesは.apng未登録)
    ".gif": "image/gif",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
}

# ComfyUI /view が受け付けるフォルダ種別(これ以外は拒否する)
_ALLOWED_FOLDER_TYPES = {"output", "input", "temp"}


def _guess_media_type(filename: str) -> str:
    """拡張子からMIMEを判定する(明示マップ優先、無ければ mimetypes)。"""
    lower = filename.lower()
    for ext, media_type in _MEDIA_TYPES.items():
        if lower.endswith(ext):
            return media_type
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _is_safe_path_component(value: str) -> bool:
    """中継パスに .. / 絶対パス / ドライブレターが含まれないことを検証する(パストラバーサル対策)。"""
    if not value:
        return True
    normalized = posixpath.normpath(value.replace("\\", "/"))
    return not (
        normalized == ".."
        or normalized.startswith("../")
        or "/../" in normalized
        or posixpath.isabs(normalized)
        or ":" in value
    )


class SubmitOut(BaseModel):
    """生成投入の応答(実行ID)。"""

    prompt_id: str


def _parse_params[ParamsT: BaseModel](model: type[ParamsT], raw: str) -> ParamsT:
    """フォームのJSON文字列をパース・検証する。失敗(範囲外含む)は 422。"""
    try:
        return model.model_validate_json(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"パラメータが不正です: {exc}") from exc


async def _run_submit(coro: Awaitable[str]) -> SubmitOut:
    """submitコルーチンを実行し、ドメイン例外を適切なHTTPステータスへ変換する。"""
    try:
        prompt_id = await coro
    except EngineBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        # ComfyUI未起動/未応答。最も多い異常系のため明確なメッセージを返す。
        raise HTTPException(
            status_code=503,
            detail="ComfyUIエンジンに接続できません。エンジンを起動してから再度お試しください。",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"生成リクエストに失敗しました: {exc}") from exc
    return SubmitOut(prompt_id=prompt_id)


# アップロード画像の最大バイト数。巨大マルチパートによるメモリ枯渇(OOM)を防ぐ。
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024  # 64MiB


async def _read_upload(upload: UploadFile) -> bytes:
    """アップロードを上限付きで読み込む。超過時は 413 を返す。"""
    size = upload.size
    if size is not None and size > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="アップロード画像が大きすぎます(上限64MiB)。")
    data = await upload.read()
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="アップロード画像が大きすぎます(上限64MiB)。")
    return data


@router.post("/text2img", response_model=SubmitOut)
async def text2img(params: GenerationParams) -> SubmitOut:
    """text2img 生成を投入する。"""
    return await _run_submit(get_service().submit_text2img(params))


@router.post("/zimage", response_model=SubmitOut)
async def zimage(params: ZImageParams) -> SubmitOut:
    """Z-Image-Turbo の text2img 生成を投入する。"""
    return await _run_submit(get_service().submit_zimage(params))


@router.post("/img2img", response_model=SubmitOut)
async def img2img(image: UploadFile, params: str = Form(...)) -> SubmitOut:
    """img2img 生成を投入する(paramsはJSON文字列、imageは入力画像)。"""
    parsed = _parse_params(GenerationParams, params)
    data = await _read_upload(image)
    filename = image.filename or "input.png"
    return await _run_submit(get_service().submit_img2img(parsed, filename, data))


@router.post("/i2v", response_model=SubmitOut)
async def i2v(image: UploadFile, params: str = Form(...)) -> SubmitOut:
    """I2V(画像→動画)生成を投入する(paramsはJSON文字列、imageは入力画像)。"""
    parsed = _parse_params(VideoParams, params)
    data = await _read_upload(image)
    filename = image.filename or "input.png"
    return await _run_submit(get_service().submit_i2v(parsed, filename, data))


@router.post("/pose", response_model=SubmitOut)
async def pose(image: UploadFile, params: str = Form(...)) -> SubmitOut:
    """ControlNet(DWPose)によるポーズ変更生成を投入する。"""
    parsed = _parse_params(PoseParams, params)
    data = await _read_upload(image)
    filename = image.filename or "pose.png"
    return await _run_submit(get_service().submit_pose(parsed, filename, data))


@router.post("/face", response_model=SubmitOut)
async def face(image: UploadFile, params: str = Form(...)) -> SubmitOut:
    """InstantIDによる顔固定生成を投入する。"""
    parsed = _parse_params(FaceParams, params)
    data = await _read_upload(image)
    filename = image.filename or "face.png"
    return await _run_submit(get_service().submit_face(parsed, filename, data))


@router.post("/upscale", response_model=SubmitOut)
async def upscale(image: UploadFile, params: str = Form(...)) -> SubmitOut:
    """アップスケール(画像拡大)を投入する。"""
    parsed = _parse_params(UpscaleParams, params)
    data = await _read_upload(image)
    filename = image.filename or "input.png"
    return await _run_submit(get_service().submit_upscale(parsed, filename, data))


@router.post("/inpaint", response_model=SubmitOut)
async def inpaint(image: UploadFile, mask: UploadFile, params: str = Form(...)) -> SubmitOut:
    """インペイント(マスク部分再生成)を投入する。"""
    parsed = _parse_params(InpaintParams, params)
    image_data = await _read_upload(image)
    mask_data = await _read_upload(mask)
    image_name = image.filename or "image.png"
    mask_name = mask.filename or "mask.png"
    return await _run_submit(
        get_service().submit_inpaint(parsed, image_name, image_data, mask_name, mask_data)
    )


@router.post("/removebg", response_model=SubmitOut)
async def removebg(image: UploadFile) -> SubmitOut:
    """背景除去を投入する。"""
    data = await _read_upload(image)
    filename = image.filename or "image.png"
    return await _run_submit(get_service().submit_removebg(filename, data))


@router.post("/flipbook", response_model=SubmitOut)
async def flipbook(params: FlipbookGenParams) -> SubmitOut:
    """パラパラ動画(AnimateDiff+AnimateLCM)の連続フレーム生成を投入する。"""
    return await _run_submit(get_service().submit_flipbook(params))


class FlipbookOut(BaseModel):
    """パラパラ動画の出力メディア参照。"""

    filename: str
    subfolder: str
    type: str
    kind: str  # "image"(GIF/APNG) または "video"(MP4)


@router.post("/flipbook/assemble", response_model=FlipbookOut)
async def flipbook_assemble(params: FlipbookAssembleIn) -> FlipbookOut:
    """生成済みコマ(グリッド1枚 or 複数枚)からパラパラ動画(GIF/APNG/MP4)を組み立てて返す。

    生成自体は既存の text2img を使うため、本エンドポイントは ffmpeg による後処理のみを行う。
    """
    settings = get_settings()
    try:
        # ffmpeg はブロッキングのため別スレッドで実行し、イベントループを塞がない。
        media = await asyncio.to_thread(assemble, settings, params)
    except FlipbookError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # ffmpeg サブプロセス/ファイルI/O の想定外失敗は、submit 系と同様に明確な文面で返す
        # (生の 500 でフロントに原因不明のエラーを出さない)。
        raise HTTPException(
            status_code=500, detail=f"パラパラ動画の組み立てに失敗しました: {exc}"
        ) from exc
    return FlipbookOut(**media)


@router.get("/{prompt_id}/result", response_model=GenerationResult)
async def result(prompt_id: str) -> GenerationResult:
    """生成の状態(running/completed/error)と画像を返す。

    result はフロントのポーリング先のため、想定外の例外でも500を返さず error 状態として返し、
    ポーリングが正常に打ち切られるようにする。
    """
    try:
        return await get_service().result(prompt_id)
    except Exception as exc:  # 予期せぬ例外もerror化(ポーリングを止めない)
        # 想定外例外(GenerationService が明示ハンドルする HTTPError/ValueError 以外)はコードの
        # バグ/契約違反の可能性が高い。error 化で握りつぶす前に、原因追跡のためスタックを残す。
        logger.exception("生成結果の取得で想定外の例外が発生しました: prompt_id=%s", prompt_id)
        return GenerationResult(state="error", images=[], error=f"結果取得に失敗しました: {exc}")


@router.get("/image")
async def image(
    filename: str,
    subfolder: str = "",
    folder_type: str = Query("output", alias="type"),
) -> Response:
    """生成画像を中継して返す(ComfyUIの /view を経由)。"""
    # ComfyUI /view へ素通しする前にパストラバーサルを防ぐ(中継元の防御に依存しない)。
    if folder_type not in _ALLOWED_FOLDER_TYPES:
        raise HTTPException(status_code=400, detail=f"不正なtypeです: {folder_type}")
    if not (_is_safe_path_component(filename) and _is_safe_path_component(subfolder)):
        raise HTTPException(status_code=400, detail="不正なファイルパスです")
    try:
        data = await get_service().fetch_image(filename, subfolder, folder_type)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        # ComfyUI未起動/未応答は 503(ファイル欠落=404 と区別し、フロントの誤認を防ぐ)。
        raise HTTPException(
            status_code=503,
            detail="ComfyUIエンジンに接続できません。エンジンを起動してから再度お試しください。",
        ) from exc
    except httpx.HTTPStatusError as exc:
        # ComfyUI /view が返したエラー。404 のみ「ファイル無し」、他は 502(中継失敗)。
        status = 404 if exc.response.status_code == httpx.codes.NOT_FOUND else 502
        raise HTTPException(status_code=status, detail=f"画像の取得に失敗しました: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"画像の取得に失敗しました: {exc}") from exc
    return Response(content=data, media_type=_guess_media_type(filename))
