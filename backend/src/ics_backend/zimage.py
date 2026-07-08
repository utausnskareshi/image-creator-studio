"""Z-Image-Turbo (Tongyi/Alibaba, 6B) の text-to-image ワークフロー組み立て。

SDXL/FLUX とはアーキが異なり、ComfyUI コア(day-0)対応の専用ノード構成で動かす:
- 拡散モデルは UNETLoader(weight_dtype=fp8_e4m3fn でload時にfp8キャスト→VRAM8GBで動作)
- テキストエンコーダは CLIPLoader(type="lumina2", Qwen3-4B)
- VAE は Flux と同一の ae.safetensors を流用(VAELoader)
- ラテントは EmptySD3LatentImage(16ch)、サンプリングは ModelSamplingAuraFlow(shift=3)
- Turbo蒸留のため KSampler は res_multistep/simple・少ステップ(8)・cfg=1

ノード構成・サンプラ値は ComfyUI 公式テンプレート(image_z_image_turbo.json)に準拠。
カスタムノードは不要(コアネイティブ)だが、Z-Image対応の比較的新しい ComfyUI が必要。
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator

from .comfy.client import JsonObject
from .limits import (
    IMAGE_MAX_DIM,
    IMAGE_MIN_DIM,
    MAX_CFG,
    MAX_SEED,
    MAX_STEPS,
    MIN_CFG,
    validate_image_resolution,
)

# Z-Image-Turbo で固定的に使うテキストエンコーダ/VAE(catalogの配置と一致させる)
_ZIMAGE_CLIP = "qwen_3_4b_fp8_mixed.safetensors"
_ZIMAGE_VAE = "ae.safetensors"
# ModelSamplingAuraFlow の shift(公式テンプレ既定)
_ZIMAGE_SHIFT = 3.0


class ZImageParams(BaseModel):
    """Z-Image-Turbo の生成パラメータ。Turbo のため少ステップ・低CFGが前提。"""

    prompt: str
    negative_prompt: str = ""
    # ComfyUIで参照する拡散モデルのファイル名(diffusion_models配下)
    diffusion_model: str
    width: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    height: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    steps: int = Field(default=8, ge=1, le=MAX_STEPS)  # Turboは8前後
    cfg: float = Field(default=1.0, ge=MIN_CFG, le=MAX_CFG)  # Turboはcfg=1
    seed: int = Field(default=0, ge=0, le=MAX_SEED)

    @model_validator(mode="after")
    def _validate_vram(self) -> Self:
        """8GB向けに解像度(8の倍数)を検証する。"""
        validate_image_resolution(self.width, self.height)
        return self


def build_zimage_workflow(params: ZImageParams) -> JsonObject:
    """Z-Image-Turbo の text2img ワークフロー(公式テンプレ準拠)を組み立てる。"""
    workflow: JsonObject = {
        # weight_dtype=fp8_e4m3fn: BF16本体をload時にfp8へキャストしVRAMを抑える(8GB対応)
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": params.diffusion_model, "weight_dtype": "fp8_e4m3fn"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": _ZIMAGE_CLIP, "type": "lumina2"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": _ZIMAGE_VAE},
        },
        "4": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": params.width, "height": params.height, "batch_size": 1},
        },
        "5": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": _ZIMAGE_SHIFT},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["2", 0]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["2", 0]},
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["5", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["4", 0],
            },
        },
        "9": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["8", 0], "vae": ["3", 0]},
        },
        "10": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS", "images": ["9", 0]},
        },
    }
    return workflow
