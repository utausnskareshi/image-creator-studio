"""背景除去のワークフロー組み立て。

背景除去ノード "Image Remove Background (rembg)" は rembg-comfyui-node(Jcd1230)拡張に依存する。
入力は image のみで、背景を除去した(透過)画像を出力する。
"""

from __future__ import annotations

from .comfy.client import JsonObject


def build_removebg_workflow(image_name: str) -> JsonObject:
    """画像の背景を除去するワークフローを組み立てる(雛形)。"""
    workflow: JsonObject = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "2": {
            "class_type": "Image Remove Background (rembg)",
            "inputs": {"image": ["1", 0]},
        },
        "3": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_nobg", "images": ["2", 0]},
        },
    }
    return workflow
