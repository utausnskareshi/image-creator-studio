"""I2V(動画)ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

from ics_backend.generation import _media_kind
from ics_backend.video import VideoParams, build_wan_i2v_workflow


def test_build_wan_i2v_workflow_structure() -> None:
    """I2Vワークフローが入力画像とフレーム数を正しく組み込むこと。"""
    # fps は既定(24)と異なる値を与え、SaveWEBM への「配線」を検証する(ハードコードとの区別)。
    params = VideoParams(
        prompt="walking", diffusion_model="wan.safetensors", length=33, fps=30
    )
    workflow = build_wan_i2v_workflow(params, "input.png")

    load = workflow["4"]
    assert isinstance(load, dict)
    load_inputs = load["inputs"]
    assert isinstance(load_inputs, dict)
    assert load_inputs["image"] == "input.png"

    img_to_video = workflow["7"]
    assert isinstance(img_to_video, dict)
    assert img_to_video["class_type"] == "Wan22ImageToVideoLatent"
    w2v_inputs = img_to_video["inputs"]
    assert isinstance(w2v_inputs, dict)
    assert w2v_inputs["length"] == 33
    assert w2v_inputs["start_image"] == ["4", 0]

    # ModelSamplingSD3(shift=8) を経由し、KSamplerは samples/positive/negative を正しく参照する
    sampling = workflow["8"]
    assert isinstance(sampling, dict)
    assert sampling["class_type"] == "ModelSamplingSD3"

    ksampler = workflow["9"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["8", 0]
    assert ks_inputs["latent_image"] == ["7", 0]
    assert ks_inputs["positive"] == ["5", 0]
    assert ks_inputs["sampler_name"] == "uni_pc"

    # SaveWEBM は crf が必須入力(未指定だと実行拒否される)。fps はパラメータが反映される。
    save = workflow["11"]
    assert isinstance(save, dict)
    assert save["class_type"] == "SaveWEBM"
    save_inputs = save["inputs"]
    assert isinstance(save_inputs, dict)
    assert "crf" in save_inputs
    assert save_inputs["fps"] == 30  # 与えた fps がそのまま SaveWEBM へ渡る(既定値と非同値で配線を証明)


def test_video_default_fps_matches_native_rate() -> None:
    """VideoParams の既定 fps は Wan2.2 5B のネイティブ 24(スローモーション化を防ぐ)。"""
    params = VideoParams(diffusion_model="wan.safetensors")
    assert params.fps == 24


def test_webm_output_is_video_kind() -> None:
    """SaveWEBM の .webm 出力は kind='video' に分類されること(フロントが<video>で表示する要)。"""
    assert _media_kind("ICS_video_00001.webm") == "video"
    assert _media_kind("ICS_00001.png") == "image"
