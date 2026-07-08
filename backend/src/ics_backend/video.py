"""動画生成(Image-to-Video)のパラメータとワークフロー組み立て。

ComfyUI公式テンプレート(video_wan2_2_5B_ti2v)に準拠した Wan 2.2 TI2V-5B の I2V 構成。
- I2Vノードは Wan22ImageToVideoLatent(samples を出力。conditioningは出さない)
- モデル経路は UNETLoader → ModelSamplingSD3(shift=8) → KSampler
- positive/negative は CLIPTextEncode から KSampler へ直結
- VAEは 5B 専用の wan2.2_vae.safetensors、テキストエンコーダは umt5(type=wan)

注意: ノード/モデル名はComfyUIのバージョンに依存しうるため、実機での最終確認を前提とする。
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator

from .comfy.client import JsonObject
from .limits import (
    MAX_CFG,
    MAX_SEED,
    MAX_STEPS_VIDEO,
    MIN_CFG,
    VIDEO_MAX_DIM,
    VIDEO_MAX_FPS,
    VIDEO_MAX_LENGTH,
    VIDEO_MIN_DIM,
    VIDEO_MIN_LENGTH,
    validate_video_resolution,
)

# Wan 2.2 TI2V-5B で固定的に使うテキストエンコーダ/VAE(catalogの配置と一致させる)
_WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
_WAN_VAE = "wan2.2_vae.safetensors"
# ModelSamplingSD3 の shift(5B公式テンプレート既定)
_WAN_SHIFT = 8.0


class VideoParams(BaseModel):
    """I2V(画像→動画)の生成パラメータ。"""

    prompt: str = ""
    negative_prompt: str = ""
    # ComfyUIで参照する動画モデルのファイル名(diffusion_models配下)
    diffusion_model: str
    width: int = Field(default=704, ge=VIDEO_MIN_DIM, le=VIDEO_MAX_DIM)
    height: int = Field(default=480, ge=VIDEO_MIN_DIM, le=VIDEO_MAX_DIM)
    length: int = Field(default=49, ge=VIDEO_MIN_LENGTH, le=VIDEO_MAX_LENGTH)  # 4n+1
    steps: int = Field(default=20, ge=1, le=MAX_STEPS_VIDEO)
    cfg: float = Field(default=5.0, ge=MIN_CFG, le=MAX_CFG)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)
    # Wan2.2 5B のネイティブフレームレート(公式: 121フレーム=5秒 ⇒ 24fps)。再生速度のみに影響する。
    fps: int = Field(default=24, ge=1, le=VIDEO_MAX_FPS)

    @model_validator(mode="after")
    def _validate_vram(self) -> Self:
        """8GB向けに解像度・フレーム数(4n+1・総量上限)を検証する。"""
        validate_video_resolution(self.width, self.height, self.length)
        return self


def build_wan_i2v_workflow(params: VideoParams, image_name: str) -> JsonObject:
    """Wan 2.2 TI2V-5B I2V ワークフロー(公式テンプレート準拠)を組み立てる。"""
    workflow: JsonObject = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": params.diffusion_model, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": _WAN_CLIP, "type": "wan"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": _WAN_VAE},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["2", 0]},
        },
        # 5B専用ノード: 入力画像から動画ラテントを作る(出力0=samples)。conditioningは経由しない
        "7": {
            "class_type": "Wan22ImageToVideoLatent",
            "inputs": {
                "vae": ["3", 0],
                "start_image": ["4", 0],
                "width": params.width,
                "height": params.height,
                "length": params.length,
                "batch_size": 1,
            },
        },
        # Wan 2.2 のスケジュールに必要なサンプリングシフト
        "8": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["1", 0], "shift": _WAN_SHIFT},
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["8", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["7", 0],
            },
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["9", 0], "vae": ["3", 0]},
        },
        "11": {
            "class_type": "SaveWEBM",
            "inputs": {
                "images": ["10", 0],
                "filename_prefix": "ICS_video",
                "fps": params.fps,
                "codec": "vp9",
                # SaveWEBMはcrfが必須入力(未指定だと実行拒否される)。32前後が標準画質
                "crf": 32.0,
            },
        },
    }
    return workflow
