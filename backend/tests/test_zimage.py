"""Z-Image-Turbo ワークフロー組み立てのテスト(ComfyUI実体に依存しない)。"""

from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import ValidationError

from ics_backend.zimage import ZImageParams, build_zimage_workflow


def test_params_resolution_multiple_of_8() -> None:
    ZImageParams(prompt="x", diffusion_model="z.safetensors", width=1024, height=1024)
    with pytest.raises(ValidationError):
        # 8の倍数でない解像度は拒否
        ZImageParams(prompt="x", diffusion_model="z.safetensors", width=1001, height=1024)


def test_workflow_zimage_nodes() -> None:
    params = ZImageParams(
        prompt="a cat",
        negative_prompt="bad",
        diffusion_model="z_image_turbo_bf16.safetensors",
        width=1024,
        height=1024,
        steps=8,
        cfg=1.0,
        seed=42,
    )
    wf = cast("dict[str, Any]", build_zimage_workflow(params))

    # 拡散モデルは UNETLoader + fp8キャスト(8GB対応)
    assert wf["1"]["class_type"] == "UNETLoader"
    assert wf["1"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"
    assert wf["1"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"
    # テキストエンコーダは CLIPLoader type=lumina2 (Qwen3-4B)
    assert wf["2"]["class_type"] == "CLIPLoader"
    assert wf["2"]["inputs"]["type"] == "lumina2"
    # 16ch ラテント + AuraFlow サンプリング
    assert wf["4"]["class_type"] == "EmptySD3LatentImage"
    assert wf["5"]["class_type"] == "ModelSamplingAuraFlow"
    # Turbo: res_multistep / simple、モデルは ModelSamplingAuraFlow 出力
    assert wf["8"]["class_type"] == "KSampler"
    assert wf["8"]["inputs"]["sampler_name"] == "res_multistep"
    assert wf["8"]["inputs"]["scheduler"] == "simple"
    assert wf["8"]["inputs"]["model"] == ["5", 0]
    assert wf["8"]["inputs"]["cfg"] == 1.0
    assert wf["8"]["inputs"]["seed"] == 42
    assert wf["9"]["class_type"] == "VAEDecode"
    assert wf["10"]["class_type"] == "SaveImage"
