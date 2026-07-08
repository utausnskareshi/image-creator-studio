"""パラパラ動画(コマ割りアニメ)のフレーム生成: AnimateDiff + AnimateLCM(SD1.5)。

ComfyUI-AnimateDiff-Evolved の Gen1 ローダー(ADE_AnimateDiffLoaderGen1)で、SD1.5 チェックポイントに
AnimateLCM モーションモジュールと LCM LoRA を適用し、一貫した連続フレーム(IMAGEバッチ)を少ステップ
(LCMサンプラ)で生成する。出力フレームは SaveImage で連番保存し、別途 ffmpeg(flipbook.py)で
GIF/APNG/MP4 に連結する(2フェーズ構成)。

VRAM8GB前提: 512×512・16コマが標準(コンテキスト窓は使わず一括生成するため、フレーム数は控えめに上限)。
ノード/設定は ComfyUI-AnimateDiff-Evolved の定義に準拠する
(beta_schedule=lcm / sampler_name=lcm / scheduler=sgm_uniform)。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .comfy.client import JsonObject
from .limits import (
    FLIPBOOK_DIM,
    FLIPBOOK_MAX_FRAMES,
    FLIPBOOK_MIN_FRAMES,
    MAX_CFG,
    MAX_SEED,
    MAX_STEPS,
    MIN_CFG,
)

# AnimateLCM の配置ファイル名(catalog の animatelcm-motion / animatelcm-lora と一致させる)
_ANIMATELCM_MOTION = "AnimateLCM_sd15_t2v.ckpt"
_ANIMATELCM_LORA = "AnimateLCM_sd15_t2v_lora.safetensors"
# AnimateLCM の LCM LoRA 強度(1.0が標準)
_LCM_LORA_STRENGTH = 1.0


class FlipbookGenParams(BaseModel):
    """パラパラ動画(AnimateDiff)の生成パラメータ。512×512固定・SD1.5チェックポイント。"""

    prompt: str
    negative_prompt: str = ""
    checkpoint: str  # SD1.5 チェックポイントのファイル名(checkpoints配下)
    frames: int = Field(default=16, ge=FLIPBOOK_MIN_FRAMES, le=FLIPBOOK_MAX_FRAMES)
    steps: int = Field(default=8, ge=1, le=MAX_STEPS)  # LCMは4〜8ステップで十分
    cfg: float = Field(default=1.8, ge=MIN_CFG, le=MAX_CFG)  # LCMは低CFG(1〜2)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)


def build_animatediff_workflow(params: FlipbookGenParams) -> JsonObject:
    """SD1.5 + AnimateLCM のComfyUIワークフロー(連続フレーム=IMAGEバッチ出力)を組み立てる。"""
    workflow: JsonObject = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        # AnimateLCM の LCM LoRA(少ステップ生成に必須)を model/clip に適用する
        "13": {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": _ANIMATELCM_LORA,
                "strength_model": _LCM_LORA_STRENGTH,
                "strength_clip": _LCM_LORA_STRENGTH,
                "model": ["4", 0],
                "clip": ["4", 1],
            },
        },
        # AnimateDiff(モーションモジュール)を適用。AnimateLCM 用に beta_schedule=lcm
        "20": {
            "class_type": "ADE_AnimateDiffLoaderGen1",
            "inputs": {
                "model": ["13", 0],
                "model_name": _ANIMATELCM_MOTION,
                "beta_schedule": "lcm",
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["13", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["13", 1]},
        },
        # frames コマ分のラテントを一括生成する(コンテキスト窓は使わない=8GBで安定)
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": FLIPBOOK_DIM,
                "height": FLIPBOOK_DIM,
                "batch_size": params.frames,
            },
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "lcm",
                "scheduler": "sgm_uniform",
                "denoise": 1.0,
                "model": ["20", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        # 標準 VAEDecode を使う。ComfyUI の VAEDecode は空きVRAMに応じてバッチを自動分割し、
        # OOM時はタイル版へ自動フォールバックするため、512×512では固定 VAEDecodeTiled(tile=画像全体で
        # 非タイル化=無効)より適応的で安全(公式実装 comfy/sd.py の VAE.decode)。
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_flipbook", "images": ["8", 0]},
        },
    }
    return workflow
