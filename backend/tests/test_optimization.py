"""VRAM最適化関連(LoRA/タイルVAE/アップスケール)のワークフロー単体テスト。"""

from __future__ import annotations

from ics_backend.generation import GenerationParams, build_text2img_workflow
from ics_backend.upscale import UpscaleParams, build_upscale_workflow


def test_lora_inserted_when_specified() -> None:
    """LoRA指定時に LoraLoader が挿入され、KSamplerがそれを参照すること。"""
    params = GenerationParams(
        prompt="x",
        checkpoint="m.safetensors",
        lora="lightning.safetensors",
        lora_strength=0.8,
    )
    workflow = build_text2img_workflow(params)

    assert "13" in workflow
    lora = workflow["13"]
    assert isinstance(lora, dict)
    assert lora["class_type"] == "LoraLoader"

    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["13", 0]


def test_no_lora_keeps_base_refs() -> None:
    """LoRA未指定時は LoraLoader を入れず、checkpointを直接参照すること。"""
    params = GenerationParams(prompt="x", checkpoint="m.safetensors")
    workflow = build_text2img_workflow(params)

    assert "13" not in workflow
    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["4", 0]


def test_tiled_vae_uses_tiled_decode() -> None:
    """tiled_vae 指定時は VAEDecodeTiled を使うこと。"""
    params = GenerationParams(prompt="x", checkpoint="m.safetensors", tiled_vae=True)
    workflow = build_text2img_workflow(params)
    decode = workflow["8"]
    assert isinstance(decode, dict)
    assert decode["class_type"] == "VAEDecodeTiled"


def test_build_upscale_workflow() -> None:
    """アップスケールワークフローが ImageUpscaleWithModel を含むこと。"""
    workflow = build_upscale_workflow(UpscaleParams(upscale_model="4x-UltraSharp.pth"), "in.png")
    upscale_node = workflow["3"]
    assert isinstance(upscale_node, dict)
    assert upscale_node["class_type"] == "ImageUpscaleWithModel"
