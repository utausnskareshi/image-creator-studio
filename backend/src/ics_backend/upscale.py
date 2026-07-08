"""画像アップスケール(ESRGAN系)のパラメータとワークフロー組み立て。

低VRAMで生成した画像を、ESRGAN系アップスケールモデル(例: 4x-UltraSharp)で高解像度化する。
"""

from __future__ import annotations

from pydantic import BaseModel

from .comfy.client import JsonObject


class UpscaleParams(BaseModel):
    """アップスケールのパラメータ。"""

    upscale_model: str  # 例: 4x-UltraSharp.pth


def build_upscale_workflow(params: UpscaleParams, image_name: str) -> JsonObject:
    """アップスケールモデルで画像を拡大するワークフローを組み立てる。"""
    workflow: JsonObject = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "2": {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": params.upscale_model},
        },
        "3": {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
        },
        "4": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_upscale", "images": ["3", 0]},
        },
    }
    return workflow
