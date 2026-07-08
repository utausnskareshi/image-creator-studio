"""アップスケール(ESRGAN系)ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

from ics_backend.upscale import UpscaleParams, build_upscale_workflow


def test_build_upscale_workflow_structure() -> None:
    """LoadImage→UpscaleModelLoader→ImageUpscaleWithModel→SaveImage の結線が正しいこと。"""
    params = UpscaleParams(upscale_model="4x-UltraSharp.pth")
    workflow = build_upscale_workflow(params, "input.png")

    load = workflow["1"]
    assert isinstance(load, dict)
    assert load["class_type"] == "LoadImage"
    load_inputs = load["inputs"]
    assert isinstance(load_inputs, dict)
    assert load_inputs["image"] == "input.png"

    loader = workflow["2"]
    assert isinstance(loader, dict)
    assert loader["class_type"] == "UpscaleModelLoader"
    loader_inputs = loader["inputs"]
    assert isinstance(loader_inputs, dict)
    assert loader_inputs["model_name"] == "4x-UltraSharp.pth"

    upscale = workflow["3"]
    assert isinstance(upscale, dict)
    assert upscale["class_type"] == "ImageUpscaleWithModel"
    upscale_inputs = upscale["inputs"]
    assert isinstance(upscale_inputs, dict)
    # アップスケールモデル(2)と入力画像(1)を正しく受ける(取り違えると動作しない)。
    assert upscale_inputs["upscale_model"] == ["2", 0]
    assert upscale_inputs["image"] == ["1", 0]

    save = workflow["4"]
    assert isinstance(save, dict)
    assert save["class_type"] == "SaveImage"
    save_inputs = save["inputs"]
    assert isinstance(save_inputs, dict)
    assert save_inputs["images"] == ["3", 0]
