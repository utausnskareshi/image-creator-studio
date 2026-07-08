"""顔固定(InstantID)のパラメータとワークフロー組み立て。

顔参照画像の人物の同一性を保ったまま、プロンプトに沿って生成する(SDXL + InstantID)。

注意: ComfyUI_InstantID 拡張ノード(InstantIDModelLoader / InstantIDFaceAnalysis /
ApplyInstantID)と InsightFace(antelopev2)に依存する。ノード名・モデル名はComfyUI環境に
応じた調整を要する雛形であり、実機検証前提とする。
"""

from __future__ import annotations

import os
from typing import Literal, Self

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


class FaceParams(BaseModel):
    """顔固定の生成パラメータ(VRAM8GB向けに制限)。"""

    prompt: str
    negative_prompt: str = ""
    checkpoint: str
    instantid_model: str = "ip-adapter.bin"
    instantid_controlnet: str = "instantid/diffusion_pytorch_model.safetensors"
    weight: float = Field(default=0.8, ge=0.0, le=1.0)  # 顔の同一性の強さ
    # InsightFace(顔解析)の実行プロバイダ。CPU 既定: 顔検出/埋め込みは軽量でCPUでも十分高速で、
    # onnxruntime-gpu の CUDA プロバイダ初期化失敗を避けられ、VRAM(8GB)を拡散生成側へ残せる。
    # cubiq InstantID が受理する値のみ許可し、不正値は API 層で 422 として早期に弾く。
    provider: Literal["CPU", "CUDA"] = "CPU"
    # 公式は1024ちょうどを避け1016等を推奨
    width: int = Field(default=1016, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    height: int = Field(default=1016, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    steps: int = Field(default=25, ge=1, le=MAX_STEPS)
    cfg: float = Field(default=5.0, ge=MIN_CFG, le=MAX_CFG)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)

    @model_validator(mode="after")
    def _validate_vram(self) -> Self:
        """8GB向けに解像度(8の倍数・総ピクセル上限)を検証する。"""
        validate_image_resolution(self.width, self.height)
        return self


def build_instantid_workflow(params: FaceParams, face_image_name: str) -> JsonObject:
    """InstantID による顔固定ワークフロー(雛形・要実機検証)。

    顔参照画像 → InsightFace解析 → ApplyInstantID で同一人物性を注入して生成する。
    """
    workflow: JsonObject = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": face_image_name},
        },
        "3": {
            "class_type": "InstantIDModelLoader",
            "inputs": {"instantid_file": params.instantid_model},
        },
        "4": {
            "class_type": "InstantIDFaceAnalysis",
            "inputs": {"provider": params.provider},
        },
        "5": {
            "class_type": "ControlNetLoader",
            # ComfyUI のモデル一覧は os.path.relpath で列挙され、Windows ではサブフォルダ区切りが
            # "\\" になる(folder_paths.recursive_search)。"/" 指定だと value_not_in_list で
            # 「モデルが見つかりません」になるため、実行OSの区切りへ正規化して一致させる。
            "inputs": {"control_net_name": params.instantid_controlnet.replace("/", os.sep)},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["1", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["1", 1]},
        },
        "8": {
            "class_type": "ApplyInstantID",
            "inputs": {
                "instantid": ["3", 0],
                "insightface": ["4", 0],
                "control_net": ["5", 0],
                "image": ["2", 0],
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "weight": params.weight,
                "start_at": 0.0,
                "end_at": 1.0,
            },
        },
        "9": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": params.width, "height": params.height, "batch_size": 1},
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                # ApplyInstantID は MODEL / positive / negative を出力する
                "model": ["8", 0],
                "positive": ["8", 1],
                "negative": ["8", 2],
                "latent_image": ["9", 0],
            },
        },
        "11": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
        },
        "12": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_face", "images": ["11", 0]},
        },
    }
    return workflow
