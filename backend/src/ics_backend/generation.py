"""画像生成サービス。

ComfyUIのワークフロー(APIフォーマット)を組み立て、ComfyClient経由で実行・結果取得する。
SDXL系の text2img / img2img、Wan系の I2V、ポーズ変更・顔固定・アップスケール・
インペイント・背景除去に対応する(各機能のワークフローは専用モジュールに分離)。
"""

from __future__ import annotations

import asyncio
from typing import Self

import httpx
from pydantic import BaseModel, Field, model_validator

from .animate import FlipbookGenParams, build_animatediff_workflow
from .comfy.client import ComfyClient, JsonObject, new_client_id
from .config import Settings
from .errors import EngineBusyError, InputValidationError
from .face import FaceParams, build_instantid_workflow
from .inpaint import InpaintParams, build_inpaint_workflow
from .insightface_setup import ensure_insightface_models
from .limits import (
    IMAGE_MAX_BATCH,
    IMAGE_MAX_DIM,
    IMAGE_MIN_DIM,
    INPUT_DECODE_MAX_PIXELS,
    INPUT_MAX_PIXELS,
    MAX_CFG,
    MAX_SEED,
    MAX_STEPS,
    MIN_CFG,
    validate_image_resolution,
)
from .pose import PoseParams, build_pose_workflow
from .removebg import build_removebg_workflow
from .upscale import UpscaleParams, build_upscale_workflow
from .util.imagesize import read_image_size
from .video import VideoParams, build_wan_i2v_workflow
from .zimage import ZImageParams, build_zimage_workflow


class GenerationParams(BaseModel):
    """生成パラメータ(VRAM8GB向けに範囲を制限)。"""

    prompt: str
    negative_prompt: str = ""
    checkpoint: str
    width: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    height: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    steps: int = Field(default=25, ge=1, le=MAX_STEPS)
    cfg: float = Field(default=7.0, ge=MIN_CFG, le=MAX_CFG)
    sampler_name: str = "euler"
    scheduler: str = "normal"
    seed: int = Field(default=0, ge=0, le=MAX_SEED)
    batch_size: int = Field(default=1, ge=1, le=IMAGE_MAX_BATCH)
    denoise: float = Field(default=1.0, ge=0.0, le=1.0)  # img2imgの変化量(1.0で完全再生成)
    lora: str | None = None  # 適用するLoRAファイル名(高速化LoRA等)。未指定なら適用しない
    lora_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    tiled_vae: bool = False  # VRAM節約のためVAEデコードをタイル化するか
    model_family: str = "sdxl"  # sdxl / flux。flux時はFLUX用ラテントを使う

    @model_validator(mode="after")
    def _validate_vram(self) -> Self:
        """8GB向けに解像度(8の倍数・総ピクセル上限)を検証する。"""
        validate_image_resolution(self.width, self.height)
        return self


class ImageRef(BaseModel):
    """生成画像/動画の参照(ComfyUIの出力情報)。"""

    filename: str
    subfolder: str
    type: str
    kind: str = "image"  # "image" または "video"


class GenerationResult(BaseModel):
    """生成の状態と結果。state は running / completed / error のいずれか。"""

    state: str
    images: list[ImageRef]
    error: str | None = None


# 動画とみなす拡張子(これ以外は画像として扱う)
_VIDEO_EXTENSIONS = (".webm", ".mp4", ".mkv", ".mov")


def _media_kind(filename: str) -> str:
    """ファイル名の拡張子から画像/動画の種別を判定する。"""
    return "video" if filename.lower().endswith(_VIDEO_EXTENSIONS) else "image"


def _friendly_exec_error(detail: str) -> str | None:
    """ComfyUI 実行エラーのうち、ユーザーが対処可能な既知パターンを日本語の助言に変換する。

    該当しなければ None を返し、呼び出し側は元の(node/type/message)文面を用いる。
    """
    if "No face detected" in detail:
        # InstantID(顔固定)の代表的なユーザー起因エラー。参照画像に検出可能な顔が無い/大きすぎる。
        return (
            "参照画像から顔を検出できませんでした。顔がはっきり写った正面向きの画像を選んでください"
            "(極端なクローズアップは避け、顔の周囲に少し余白がある画像が確実です)。"
        )
    return None


def _check_input_pixels(image_bytes: bytes, max_pixels: int, label: str) -> None:
    """入力画像が大きすぎる場合に拒否する(VRAM保護)。寸法を判定できない場合は通す。"""
    size = read_image_size(image_bytes)
    if size is None:
        return
    width, height = size
    if width * height > max_pixels:
        raise InputValidationError(
            f"{label}の入力画像が大きすぎます({width}×{height})。"
            f"合計 {max_pixels:,} ピクセル以下にしてください。"
        )


def _may_have_exif_rotation(data: bytes) -> bool:
    """EXIF Orientation による表示時回転が起こりうる形式(JPEG/WebP)か。

    PNG/BMP/GIF には EXIF 回転が無く、ComfyUI(LoadImage の exif_transpose)でも回転されない。
    """
    return data[:3] == b"\xff\xd8\xff" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _check_mask_matches_image(image_bytes: bytes, mask_bytes: bytes) -> None:
    """マスクと入力画像の縦横比が大きく異なる場合に拒否する(誤った領域の再生成を防ぐ)。

    ComfyUI はマスクを画像ラテントの寸法へリサイズするため、比率が異なるマスクは引き伸ばされ、
    意図しない領域が再生成される(クラッシュせず静かに誤結果になる)。同一比率(解像度違い)は
    整合的にリサイズされるため許容する。どちらかの寸法を判定できない場合は通す(ComfyUI 側に委ねる)。
    """
    image_size = read_image_size(image_bytes)
    mask_size = read_image_size(mask_bytes)
    if image_size is None or mask_size is None:
        return
    iw, ih = image_size
    mw, mh = mask_size
    if iw <= 0 or ih <= 0 or mw <= 0 or mh <= 0:
        return
    image_aspect = iw / ih
    mask_aspect = mw / mh
    tol = 0.02 * image_aspect
    # 縦横比が一致すればOK(解像度違い・数pxの微差は許容)。
    if abs(image_aspect - mask_aspect) <= tol:
        return
    # EXIF Orientation を持ちうる形式(JPEG/WebP)の画像/マスクは ComfyUI 側(LoadImage/
    # LoadImageMask はどちらにも exif_transpose を適用)で回転されるため、外部エディタで「表示どおり
    # の向き」で作った縦横入れ替えマスクが正しい場合がある。これを誤って弾かないよう、画像とマスクの
    # どちらかが JPEG/WebP のときは反転比(1/aspect)も許容する(片方だけ回転する組合せ: PNG画像+
    # 回転JPEGマスク等も救う)。両方 PNG/BMP/GIF なら EXIF 回転が無く反転比マスクが正しくなるケースが
    # 無いため従来どおり拒否する(90度違いの誤マスクが静かに適用され意図しない領域が再生成されるのを防ぐ)。
    if (
        _may_have_exif_rotation(image_bytes) or _may_have_exif_rotation(mask_bytes)
    ) and abs(image_aspect - 1.0 / mask_aspect) <= tol:
        return
    raise InputValidationError(
        f"マスクの縦横比が入力画像と一致しません(画像 {iw}×{ih} / マスク {mw}×{mh})。"
        "入力画像と同じ寸法・比率のマスク画像を指定してください。"
    )


def _apply_optional_lora(
    workflow: JsonObject, params: GenerationParams
) -> tuple[list[object], list[object]]:
    """LoRA指定があれば LoraLoader を挿入し、以降が参照する (model, clip) を返す。

    CheckpointLoader がノード "4" であることを前提とする(text2img/img2img専用)。
    """
    if params.lora:
        workflow["13"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": params.lora,
                "strength_model": params.lora_strength,
                "strength_clip": params.lora_strength,
                "model": ["4", 0],
                "clip": ["4", 1],
            },
        }
        return ["13", 0], ["13", 1]
    return ["4", 0], ["4", 1]


def _apply_decode_and_save(
    workflow: JsonObject, params: GenerationParams, latent_ref: list[object]
) -> None:
    """VAEデコード(タイル化可)と保存ノードを追加する。"""
    decode_inputs: JsonObject = {"samples": latent_ref, "vae": ["4", 2]}
    if params.tiled_vae:
        # ComfyUI の VAEDecodeTiled は tile_size に加え overlap/temporal_size/temporal_overlap も
        # 必須入力(APIプロンプトはウィジェット既定を自動補完しないため全指定が要る。未指定だと
        # 「Required input is missing」で 422 になり、タイルVAE有効時の生成が失敗していた)。
        # 公式既定値を明示する。temporal_* は動画VAE専用で画像VAE(SDXL/FLUX)では無視される。
        decode_inputs["tile_size"] = 512
        decode_inputs["overlap"] = 64
        decode_inputs["temporal_size"] = 64
        decode_inputs["temporal_overlap"] = 8
    workflow["8"] = {
        "class_type": "VAEDecodeTiled" if params.tiled_vae else "VAEDecode",
        "inputs": decode_inputs,
    }
    workflow["9"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "ICS", "images": ["8", 0]},
    }


def _flux_positive_and_cfg(
    workflow: JsonObject, params: GenerationParams, positive_ref: list[object]
) -> tuple[list[object], float]:
    """FLUX時はFluxGuidanceを挿入しpositive参照とcfg=1.0を返す。SDXL等はそのまま返す。

    FLUXは蒸留ガイダンスのためCFGは1.0固定が前提で、誘導の強さはFluxGuidanceノードで指定する。
    CFG=1.0ではnegativeは評価されないため、negative側はそのまま接続しておけばよい。
    """
    if params.model_family != "flux":
        return positive_ref, params.cfg
    workflow["14"] = {
        "class_type": "FluxGuidance",
        "inputs": {"conditioning": positive_ref, "guidance": 3.5},
    }
    return ["14", 0], 1.0


def build_text2img_workflow(params: GenerationParams) -> JsonObject:
    """SDXL系 text2img のComfyUIワークフロー(LoRA/タイルVAE対応)を組み立てる。"""
    # FLUXは16chラテントのため EmptySD3LatentImage を使う(SDXLは EmptyLatentImage)。
    latent_class = "EmptySD3LatentImage" if params.model_family == "flux" else "EmptyLatentImage"
    workflow: JsonObject = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        "5": {
            "class_type": latent_class,
            "inputs": {
                "width": params.width,
                "height": params.height,
                "batch_size": params.batch_size,
            },
        },
    }
    model_ref, clip_ref = _apply_optional_lora(workflow, params)
    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": params.prompt, "clip": clip_ref},
    }
    workflow["7"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": params.negative_prompt, "clip": clip_ref},
    }
    positive_ref, cfg = _flux_positive_and_cfg(workflow, params, ["6", 0])
    workflow["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": params.seed,
            "steps": params.steps,
            "cfg": cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": 1.0,  # text2imgは常に全再生成(denoise=1.0固定)
            "model": model_ref,
            "positive": positive_ref,
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    _apply_decode_and_save(workflow, params, ["3", 0])
    return workflow


def build_img2img_workflow(params: GenerationParams, image_name: str) -> JsonObject:
    """SDXL系 img2img のワークフロー(LoRA/タイルVAE対応)を組み立てる。"""
    workflow: JsonObject = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        "10": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        # 8GB VRAM向け: 入力画像を約1メガピクセルへ縮小しOOMを避ける(アスペクト比維持)
        "12": {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": ["10", 0],
                "upscale_method": "lanczos",
                "megapixels": 1.0,
                # ComfyUI の advanced 入力(既定1)。縮小単位を1に固定する意図で明示する。
                "resolution_steps": 1,
            },
        },
        "11": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["12", 0], "vae": ["4", 2]},
        },
    }
    model_ref, clip_ref = _apply_optional_lora(workflow, params)
    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": params.prompt, "clip": clip_ref},
    }
    workflow["7"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": params.negative_prompt, "clip": clip_ref},
    }
    positive_ref, cfg = _flux_positive_and_cfg(workflow, params, ["6", 0])
    workflow["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": params.seed,
            "steps": params.steps,
            "cfg": cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": params.denoise,
            "model": model_ref,
            "positive": positive_ref,
            "negative": ["7", 0],
            "latent_image": ["11", 0],
        },
    }
    _apply_decode_and_save(workflow, params, ["3", 0])
    return workflow


class GenerationService:
    """ComfyUIを用いた生成の実行・結果取得を担う。"""

    def __init__(self, settings: Settings, client: ComfyClient) -> None:
        self._settings = settings
        self._client = client
        # アプリ全体で同時に1ジョブのみ実行するための投入ロック(VRAM保護)。
        self._submit_lock = asyncio.Lock()

    async def _submit(self, workflow: JsonObject) -> str:
        """実行中でなければワークフローを投入する(VRAM8GBで1ジョブずつ)。"""
        async with self._submit_lock:
            await self._guard_busy()
            return await self._client.queue_prompt(workflow, new_client_id())

    async def _guard_busy(self) -> None:
        """実行中/キュー待ちのジョブがあれば EngineBusyError を送出する。"""
        try:
            queue = await self._client.get_queue()
        except (httpx.HTTPError, ValueError):
            return  # キュー取得失敗時は排他判定をスキップ(queue_prompt側で再検出される)
        running = queue.get("queue_running")
        pending = queue.get("queue_pending")
        busy = (isinstance(running, list) and len(running) > 0) or (
            isinstance(pending, list) and len(pending) > 0
        )
        if busy:
            raise EngineBusyError("別の生成を実行中です。完了してから再度実行してください。")

    async def submit_text2img(self, params: GenerationParams) -> str:
        """text2img を投入し prompt_id を返す。"""
        workflow = build_text2img_workflow(params)
        return await self._submit(workflow)

    async def submit_zimage(self, params: ZImageParams) -> str:
        """Z-Image-Turbo の text2img を投入し prompt_id を返す。"""
        workflow = build_zimage_workflow(params)
        return await self._submit(workflow)

    async def submit_img2img(
        self, params: GenerationParams, image_filename: str, image_bytes: bytes
    ) -> str:
        """入力画像をアップロードして img2img を投入し prompt_id を返す。"""
        # 過大入力を投入前に拒否する。グラフ内 ImageScaleToTotalPixels の縮小は LoadImage の
        # フル解像度デコード『後』に走るため、高圧縮の巨大画像は縮小前に ComfyUI の RAM を枯渇させうる。
        # 上限はデコード保護用(67MP)。入力はWF内で1MPへ縮小され生成解像度を駆動しないため、
        # 通常の写真(12〜48MP)は拒否せず、病的な巨大画像のみ弾く。
        _check_input_pixels(image_bytes, INPUT_DECODE_MAX_PIXELS, "画像変換")
        uploaded = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_img2img_workflow(params, uploaded)
        return await self._submit(workflow)

    async def submit_i2v(
        self, params: VideoParams, image_filename: str, image_bytes: bytes
    ) -> str:
        """入力画像をアップロードして I2V(動画)を投入し prompt_id を返す。"""
        # 巨大入力のフル解像度デコードによる RAM 枯渇を防ぐため投入前に拒否する。入力はWF内で
        # 指定 width/height へ縮小されるため、上限はデコード保護用(67MP)とし通常の写真は通す。
        _check_input_pixels(image_bytes, INPUT_DECODE_MAX_PIXELS, "動画生成")
        uploaded = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_wan_i2v_workflow(params, uploaded)
        return await self._submit(workflow)

    async def submit_pose(
        self, params: PoseParams, image_filename: str, image_bytes: bytes
    ) -> str:
        """ポーズ参照画像をアップロードして ControlNet ポーズ変更を投入する。"""
        # 巨大入力のフル解像度デコードによる RAM 枯渇を防ぐため投入前に拒否する。参照画像は
        # DWPose が縮小して姿勢抽出するため、上限はデコード保護用(67MP)とし通常の写真は通す。
        _check_input_pixels(image_bytes, INPUT_DECODE_MAX_PIXELS, "ポーズ変更")
        uploaded = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_pose_workflow(params, uploaded)
        return await self._submit(workflow)

    async def submit_face(
        self, params: FaceParams, image_filename: str, image_bytes: bytes
    ) -> str:
        """顔参照画像をアップロードして InstantID 顔固定生成を投入する。"""
        # 巨大入力のフル解像度デコードによる RAM 枯渇を防ぐため投入前に拒否する。参照画像は
        # 顔検出時に縮小されるため、上限はデコード保護用(67MP)とし通常の写真は通す。
        _check_input_pixels(image_bytes, INPUT_DECODE_MAX_PIXELS, "顔を保つ")
        # cubiq InstantID は antelopev2 を ComfyUI 標準 models 配下から読み(extra_model_paths 非対応)、
        # 未配置だと GitHub 自動DL(失敗しやすい)に頼って AssertionError になる。投入直前に
        # 導入済み onnx を標準配下へ複製し、起動後の導入にも追随させる(I/Oはスレッドで実行)。
        await asyncio.to_thread(ensure_insightface_models, self._settings)
        uploaded = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_instantid_workflow(params, uploaded)
        return await self._submit(workflow)

    async def submit_upscale(
        self, params: UpscaleParams, image_filename: str, image_bytes: bytes
    ) -> str:
        """画像をアップロードしてアップスケールを投入する。"""
        _check_input_pixels(image_bytes, INPUT_MAX_PIXELS, "アップスケール")
        uploaded = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_upscale_workflow(params, uploaded)
        return await self._submit(workflow)

    async def submit_inpaint(
        self,
        params: InpaintParams,
        image_filename: str,
        image_bytes: bytes,
        mask_filename: str,
        mask_bytes: bytes,
    ) -> str:
        """画像とマスクをアップロードしてインペイントを投入する。"""
        _check_input_pixels(image_bytes, INPUT_MAX_PIXELS, "インペイント")
        # マスクも生のまま LoadImageMask がフル解像度でデコードするため、画像と同様に過大入力を拒否する
        # (高圧縮の巨大マスクがアップロード上限を潜り抜けメモリ枯渇させるのを防ぐ)。
        _check_input_pixels(mask_bytes, INPUT_MAX_PIXELS, "インペイントのマスク")
        # マスクは別ファイルで受け取るため、画像と比率が異なると誤った領域を再生成する。事前に弾く。
        _check_mask_matches_image(image_bytes, mask_bytes)
        image_ref = await self._client.upload_image(image_filename, image_bytes)
        mask_ref = await self._client.upload_image(mask_filename, mask_bytes)
        workflow = build_inpaint_workflow(params, image_ref, mask_ref)
        return await self._submit(workflow)

    async def submit_removebg(self, image_filename: str, image_bytes: bytes) -> str:
        """画像をアップロードして背景除去を投入する。"""
        # 他機能(upscale/inpaint)と同様に過大入力を拒否する。removebg は縮小ノードを挟まず
        # 生画像を rembg に渡すため、8GB VRAM 保護のため入力ピクセル数の上限を課す。
        _check_input_pixels(image_bytes, INPUT_MAX_PIXELS, "背景除去")
        image_ref = await self._client.upload_image(image_filename, image_bytes)
        workflow = build_removebg_workflow(image_ref)
        return await self._submit(workflow)

    async def submit_flipbook(self, params: FlipbookGenParams) -> str:
        """パラパラ動画(AnimateDiff+AnimateLCM)の連続フレーム生成を投入し prompt_id を返す。"""
        workflow = build_animatediff_workflow(params)
        return await self._submit(workflow)

    async def result(self, prompt_id: str) -> GenerationResult:
        """生成の状態(running/completed/error)と画像を返す。

        ComfyUI未応答・実行エラーを明示的に error として返し、
        呼び出し側(フロント)が無限にポーリングし続けないようにする。
        """
        try:
            history = await self._client.get_history(prompt_id)
        except (httpx.HTTPError, ValueError):
            # 通信失敗・不正JSON(JSONDecodeErrorはValueError派生)を明示的にerror化する
            return GenerationResult(
                state="error",
                images=[],
                error="ComfyUIエンジンが応答しません(起動していない可能性があります)",
            )

        # ComfyUI が想定外(非dict)の応答を返した場合も error として返し、ポーリング契約を守る
        # (history.get の AttributeError で汎用エラーに化けるのを防ぐ)。
        history_obj: object = history
        if not isinstance(history_obj, dict):
            return GenerationResult(
                state="error",
                images=[],
                error="ComfyUIエンジンが応答しません(不正な応答を受信しました)",
            )
        entry = history.get(prompt_id)
        if not isinstance(entry, dict):
            # まだ履歴に無い = キュー待ち/実行中
            return GenerationResult(state="running", images=[])

        images = self._collect_media(entry)
        status = entry.get("status")
        status_str = self._status_str(status)

        if status_str == "error":
            return GenerationResult(
                state="error", images=images, error=self._error_message(status)
            )
        if images or status_str == "success":
            return GenerationResult(state="completed", images=images)
        return GenerationResult(state="running", images=[])

    @staticmethod
    def _status_str(status: object) -> str:
        """history の status から status_str を安全に取り出す。"""
        if isinstance(status, dict):
            raw = status.get("status_str")
            if isinstance(raw, str):
                return raw
        return ""

    @staticmethod
    def _error_message(status: object) -> str:
        """history の status.messages から実行エラーの内容を取り出す。"""
        if isinstance(status, dict):
            messages = status.get("messages")
            if isinstance(messages, list):
                # messages は [["type", {...}], ...] 形式。execution_error を探す。
                for msg in messages:
                    if (
                        isinstance(msg, list)
                        and len(msg) >= 2
                        and msg[0] == "execution_error"
                        and isinstance(msg[1], dict)
                    ):
                        info = msg[1]
                        # node_type / exception_type / exception_message を結合する。
                        # AssertionError 等は exception_message が空のことがあり、空のまま返すと
                        # 画面に「空のエラー枠」が出るため、ノード名・例外種別で意味のある文面にする。
                        parts = [
                            str(info[key])
                            for key in ("node_type", "exception_type", "exception_message")
                            if isinstance(info.get(key), str) and info.get(key)
                        ]
                        if parts:
                            detail = " / ".join(parts)
                            # よくあるユーザー起因のエラーは分かりやすい日本語の助言に置き換える。
                            return _friendly_exec_error(detail) or ("実行エラー: " + detail)
        return "生成中にエラーが発生しました"

    def _collect_media(self, entry: dict[str, object]) -> list[ImageRef]:
        """履歴エントリの outputs から画像/動画の参照を集める(images/gifs/videos)。"""
        outputs = entry.get("outputs")
        if not isinstance(outputs, dict):
            return []

        media: list[ImageRef] = []
        seen: set[tuple[str, str, str]] = set()
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for key in ("images", "gifs", "videos"):
                items = node_output.get(key)
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    filename = item.get("filename")
                    subfolder = item.get("subfolder")
                    folder_type = item.get("type")
                    if not (
                        isinstance(filename, str)
                        and isinstance(subfolder, str)
                        and isinstance(folder_type, str)
                    ):
                        continue
                    identity = (filename, subfolder, folder_type)
                    if identity in seen:
                        continue  # ノード跨ぎ/キー跨ぎの重複を排除
                    seen.add(identity)
                    media.append(
                        ImageRef(
                            filename=filename,
                            subfolder=subfolder,
                            type=folder_type,
                            kind=_media_kind(filename),
                        )
                    )
        return media

    async def fetch_image(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        """生成画像のバイト列を取得する(フロントへの中継用)。"""
        return await self._client.get_image(filename, subfolder, folder_type)
