"""顔固定(InstantID)ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from ics_backend.face import FaceParams, build_instantid_workflow


def test_build_instantid_workflow_structure() -> None:
    """ApplyInstantIDに顔画像とweightが渡り、KSamplerがその出力を使うこと。"""
    params = FaceParams(prompt="portrait", checkpoint="model.safetensors", weight=0.9)
    workflow = build_instantid_workflow(params, "face.png")

    apply = workflow["8"]
    assert isinstance(apply, dict)
    assert apply["class_type"] == "ApplyInstantID"
    apply_inputs = apply["inputs"]
    assert isinstance(apply_inputs, dict)
    assert apply_inputs["weight"] == 0.9
    assert apply_inputs["image"] == ["2", 0]

    ksampler = workflow["10"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    # ApplyInstantID の MODEL/positive/negative 出力を使う
    assert ks_inputs["model"] == ["8", 0]
    assert ks_inputs["positive"] == ["8", 1]
    assert ks_inputs["negative"] == ["8", 2]


def test_instantid_controlnet_name_uses_os_separator() -> None:
    """ControlNet名のパス区切りを実行OSの区切りへ正規化すること(Windowsのvalue_not_in_list回避)。

    ComfyUI は models 一覧を os.path.relpath で列挙するため Windows ではサブフォルダ区切りが
    "\\" になる。ワークフローの "/" 指定だとモデル未検出になるため OS 区切りへ揃える(過去バグの回帰防止)。
    """
    params = FaceParams(prompt="p", checkpoint="m.safetensors")
    workflow = build_instantid_workflow(params, "face.png")

    loader = workflow["5"]
    assert isinstance(loader, dict)
    assert loader["class_type"] == "ControlNetLoader"
    loader_inputs = loader["inputs"]
    assert isinstance(loader_inputs, dict)
    # 既定 "instantid/diffusion_pytorch_model.safetensors" が OS 区切りへ正規化される。
    assert loader_inputs["control_net_name"] == f"instantid{os.sep}diffusion_pytorch_model.safetensors"


def test_instantid_face_analysis_receives_provider() -> None:
    """InstantIDFaceAnalysis(4)に provider(既定CPU)が渡ること。

    CPU 既定は CUDA プロバイダ初期化失敗の回避策。ワークフローへ確実に反映されることを固定する。
    """
    params = FaceParams(prompt="p", checkpoint="m.safetensors")
    workflow = build_instantid_workflow(params, "face.png")

    analysis = workflow["4"]
    assert isinstance(analysis, dict)
    assert analysis["class_type"] == "InstantIDFaceAnalysis"
    analysis_inputs = analysis["inputs"]
    assert isinstance(analysis_inputs, dict)
    assert analysis_inputs["provider"] == "CPU"


def test_face_provider_default_is_cpu() -> None:
    """provider の既定値は大文字の "CPU" であること。"""
    params = FaceParams(prompt="portrait", checkpoint="model.safetensors")
    assert params.provider == "CPU"


@pytest.mark.parametrize("provider", ["CPU", "CUDA"])
def test_face_provider_accepts_valid_values(provider: str) -> None:
    """cubiq InstantID が受理する大文字の "CPU"/"CUDA" は成功すること。"""
    params = FaceParams(
        prompt="portrait", checkpoint="model.safetensors", provider=provider
    )
    assert params.provider == provider


@pytest.mark.parametrize("provider", ["cuda", "cpu", "Cpu", "Cuda", "gpu", ""])
def test_face_provider_rejects_invalid_values(provider: str) -> None:
    """小文字("cuda"/"cpu")や "Cpu" など不正値は ValidationError で弾かれること。"""
    with pytest.raises(ValidationError):
        FaceParams(
            prompt="portrait", checkpoint="model.safetensors", provider=provider
        )
