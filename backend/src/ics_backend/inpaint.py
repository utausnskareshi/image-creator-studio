"""インペイント(マスク部分再生成)のワークフロー組み立て。

画像とマスク(白=再生成領域)を入力し、マスク部分をプロンプトに沿って再生成する。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .comfy.client import JsonObject
from .limits import MAX_CFG, MAX_SEED, MAX_STEPS, MIN_CFG


class InpaintParams(BaseModel):
    """インペイントの生成パラメータ(VRAM8GB向けに範囲制限)。"""

    prompt: str
    negative_prompt: str = ""
    checkpoint: str
    denoise: float = Field(default=0.9, ge=0.0, le=1.0)
    steps: int = Field(default=25, ge=1, le=MAX_STEPS)
    cfg: float = Field(default=7.0, ge=MIN_CFG, le=MAX_CFG)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)
    grow_mask: int = Field(default=6, ge=0, le=64)  # マスク境界を広げる量(なじみを良くする)


def build_inpaint_workflow(params: InpaintParams, image_name: str, mask_name: str) -> JsonObject:
    """SDXL系 インペイントのワークフローを組み立てる。"""
    workflow: JsonObject = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "3": {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask_name, "channel": "red"},
        },
        # マスク境界を広げて再生成領域をなじませる(grow_mask=0なら実質 no-op)。
        "10": {
            "class_type": "GrowMask",
            "inputs": {"mask": ["3", 0], "expand": params.grow_mask, "tapered_corners": True},
        },
        # 画像をVAEエンコードし、マスク領域のみへノイズマスクを設定する。VAEEncodeForInpaint と違い
        # マスク下をグレーに潰さないため、denoise<1.0 でも元画像を保持しつつ馴染ませられる
        # (公式: 低 denoise で馴染ませる用途は SetLatentNoiseMask を使う)。
        "11": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["2", 0], "vae": ["1", 2]},
        },
        "4": {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": ["11", 0], "mask": ["10", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["1", 1]},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["1", 1]},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": params.denoise,
                "model": ["1", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["4", 0],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["1", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_inpaint", "images": ["8", 0]},
        },
    }
    return workflow
