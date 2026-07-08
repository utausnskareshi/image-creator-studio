"""ポーズ変更(ControlNet + DWPose)のパラメータとワークフロー組み立て。

入力画像から DWPose で姿勢を抽出し、SDXL Union ControlNet でそのポーズに沿って生成する。

注意: DWPose 前処理は comfyui_controlnet_aux 拡張ノード(DWPreprocessor)に依存する。
ノード名・ControlNetモデル名はComfyUI環境に応じた調整を要する雛形であり、実機検証前提とする。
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


class PoseParams(BaseModel):
    """ポーズ変更の生成パラメータ(VRAM8GB向けに制限)。"""

    prompt: str
    negative_prompt: str = ""
    checkpoint: str
    controlnet: str  # ControlNet(Union)のファイル名
    strength: float = Field(default=0.8, ge=0.0, le=2.0)
    width: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    height: int = Field(default=1024, ge=IMAGE_MIN_DIM, le=IMAGE_MAX_DIM)
    steps: int = Field(default=25, ge=1, le=MAX_STEPS)
    cfg: float = Field(default=7.0, ge=MIN_CFG, le=MAX_CFG)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)

    @model_validator(mode="after")
    def _validate_vram(self) -> Self:
        """8GB向けに解像度(8の倍数・総ピクセル上限)を検証する。"""
        validate_image_resolution(self.width, self.height)
        return self


def build_pose_workflow(params: PoseParams, pose_image_name: str) -> JsonObject:
    """DWPose + Union ControlNet によるポーズ変更ワークフロー(雛形・要実機検証)。

    入力画像(ポーズ参照)→ DWPreprocessor で姿勢抽出 → ControlNetApplyAdvanced で
    プロンプトの人物にポーズを適用する。
    """
    workflow: JsonObject = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": params.checkpoint},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": pose_image_name},
        },
        # DWPose 前処理(comfyui_controlnet_aux 拡張)。姿勢画像を生成する。
        "3": {
            "class_type": "DWPreprocessor",
            "inputs": {
                "image": ["2", 0],
                # 使用モデルを ONNX に固定する(onnxruntime-gpu 導入済み)。カタログから
                # yzd-v/DWPose の yolox_l.onnx / dw-ll_ucoco_384.onnx を事前導入しておくことで、
                # 実行時の遅延ダウンロード(パス長超過で失敗)を避け、オフラインでも動作する。
                "bbox_detector": "yolox_l.onnx",
                "pose_estimator": "dw-ll_ucoco_384.onnx",
                # xinsir Union ControlNet は body のみで学習されているため hand/face は無効化する
                "detect_hand": "disable",
                "detect_body": "enable",
                "detect_face": "disable",
                "resolution": 512,
                # xinsir(xinsr) 系 ControlNet 向けに骨格スティック幅を調整
                "scale_stick_for_xinsr_cn": "enable",
            },
        },
        "4": {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": params.controlnet},
        },
        # Union ControlNet は制御タイプの明示が必要(ポーズなので openpose)
        "12": {
            "class_type": "SetUnionControlNetType",
            "inputs": {"control_net": ["4", 0], "type": "openpose"},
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
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": ["5", 0],
                "negative": ["6", 0],
                "control_net": ["12", 0],
                "image": ["3", 0],
                "strength": params.strength,
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        },
        "8": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": params.width, "height": params.height, "batch_size": 1},
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["1", 0],
                # ControlNetApplyAdvanced は positive/negative を出力する
                "positive": ["7", 0],
                "negative": ["7", 1],
                "latent_image": ["8", 0],
            },
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["9", 0], "vae": ["1", 2]},
        },
        "11": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ICS_pose", "images": ["10", 0]},
        },
    }
    return workflow
