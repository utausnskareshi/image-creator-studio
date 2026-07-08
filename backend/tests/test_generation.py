"""生成ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

from pathlib import Path
from typing import cast

from ics_backend.comfy.client import ComfyClient, JsonObject
from ics_backend.config import Settings
from ics_backend.generation import (
    GenerationParams,
    GenerationService,
    build_img2img_workflow,
    build_text2img_workflow,
)


def test_build_text2img_workflow_structure() -> None:
    """text2img のノード構成と主要パラメータが正しく組み立てられること。"""
    params = GenerationParams(prompt="a cat", checkpoint="model.safetensors")
    workflow = build_text2img_workflow(params)
    assert {"3", "4", "5", "6", "7", "8", "9"}.issubset(workflow.keys())

    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    assert ksampler["class_type"] == "KSampler"
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["latent_image"] == ["5", 0]
    assert ks_inputs["denoise"] == 1.0

    positive = workflow["6"]
    assert isinstance(positive, dict)
    pos_inputs = positive["inputs"]
    assert isinstance(pos_inputs, dict)
    assert pos_inputs["text"] == "a cat"


def test_build_img2img_workflow_uses_loaded_image() -> None:
    """img2img は入力画像をLoadImage/VAEEncodeしKSamplerのlatentに繋ぐこと。"""
    params = GenerationParams(prompt="x", checkpoint="m.safetensors", denoise=0.6)
    workflow = build_img2img_workflow(params, "input.png")
    assert "10" in workflow  # LoadImage
    assert "11" in workflow  # VAEEncode

    load = workflow["10"]
    assert isinstance(load, dict)
    load_inputs = load["inputs"]
    assert isinstance(load_inputs, dict)
    assert load_inputs["image"] == "input.png"

    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["denoise"] == 0.6
    assert ks_inputs["latent_image"] == ["11", 0]


def test_flux_family_uses_sd3_latent() -> None:
    """model_family=flux のとき FLUX用ラテント(EmptySD3LatentImage)を使うこと。"""
    params = GenerationParams(
        prompt="x", checkpoint="flux1-schnell-fp8.safetensors", model_family="flux"
    )
    workflow = build_text2img_workflow(params)
    latent = workflow["5"]
    assert isinstance(latent, dict)
    assert latent["class_type"] == "EmptySD3LatentImage"


def test_sdxl_family_uses_standard_latent() -> None:
    """既定(sdxl)では EmptyLatentImage を使うこと。"""
    params = GenerationParams(prompt="x", checkpoint="model.safetensors")
    workflow = build_text2img_workflow(params)
    latent = workflow["5"]
    assert isinstance(latent, dict)
    assert latent["class_type"] == "EmptyLatentImage"


def test_flux_family_applies_guidance_and_cfg1() -> None:
    """FLUX時はFluxGuidanceを挿入し、KSampler cfgを1.0/positiveを誘導経由にすること。"""
    params = GenerationParams(
        prompt="x", checkpoint="flux1-schnell-fp8.safetensors", model_family="flux", cfg=7.0
    )
    workflow = build_text2img_workflow(params)
    guidance = workflow["14"]
    assert isinstance(guidance, dict)
    assert guidance["class_type"] == "FluxGuidance"
    guidance_inputs = guidance["inputs"]
    assert isinstance(guidance_inputs, dict)
    assert guidance_inputs["conditioning"] == ["6", 0]

    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["cfg"] == 1.0  # FLUXはCFG=1.0固定
    assert ks_inputs["positive"] == ["14", 0]  # 誘導はFluxGuidance経由


def test_sdxl_family_keeps_cfg_without_guidance() -> None:
    """SDXL時はFluxGuidanceを挿入せず、指定したcfgをそのまま使うこと。"""
    params = GenerationParams(prompt="x", checkpoint="m.safetensors", cfg=7.0)
    workflow = build_text2img_workflow(params)
    assert "14" not in workflow
    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["cfg"] == 7.0
    assert ks_inputs["positive"] == ["6", 0]


def test_build_img2img_scales_input_to_total_pixels() -> None:
    """img2img は LoadImage→ImageScaleToTotalPixels→VAEEncode の順で入力を約1MPへ縮小すること。

    8GB VRAM で巨大入力による OOM を避ける要となる縮小ノードの存在と結線を固定する。
    """
    params = GenerationParams(prompt="x", checkpoint="m.safetensors", denoise=0.6)
    workflow = build_img2img_workflow(params, "input.png")

    scale = workflow["12"]
    assert isinstance(scale, dict)
    assert scale["class_type"] == "ImageScaleToTotalPixels"
    scale_inputs = scale["inputs"]
    assert isinstance(scale_inputs, dict)
    assert scale_inputs["image"] == ["10", 0]  # LoadImage から受ける
    assert scale_inputs["megapixels"] == 1.0
    assert scale_inputs["upscale_method"] == "lanczos"  # 縮小品質(意図した既定)を固定する

    encode = workflow["11"]
    assert isinstance(encode, dict)
    assert encode["class_type"] == "VAEEncode"
    encode_inputs = encode["inputs"]
    assert isinstance(encode_inputs, dict)
    assert encode_inputs["pixels"] == ["12", 0]  # 縮小後の画像をエンコードする


def test_optional_lora_inserts_loader_and_rewires_model_clip() -> None:
    """LoRA指定時は LoraLoader(13)を挿入し、以降の model/clip 参照を LoraLoader 出力へ繋ぐこと。

    text2img/img2img 共有の _apply_optional_lora の再配線を固定する(誤配線=LoRA無効を防ぐ)。
    """
    params = GenerationParams(
        prompt="x", checkpoint="m.safetensors", lora="speed.safetensors", lora_strength=0.8
    )
    workflow = build_text2img_workflow(params)

    lora = workflow["13"]
    assert isinstance(lora, dict)
    assert lora["class_type"] == "LoraLoader"
    lora_inputs = lora["inputs"]
    assert isinstance(lora_inputs, dict)
    assert lora_inputs["lora_name"] == "speed.safetensors"
    # LoRA は model/clip 双方に効かせ、双方を checkpoint(4)から受ける(clip側の誤配線=CLIP LoRA無効を防ぐ)。
    assert lora_inputs["strength_model"] == 0.8
    assert lora_inputs["strength_clip"] == 0.8
    assert lora_inputs["model"] == ["4", 0]
    assert lora_inputs["clip"] == ["4", 1]

    # CLIPTextEncode(6)と KSampler(3)は LoraLoader 出力(13)を参照する。
    positive = workflow["6"]
    assert isinstance(positive, dict)
    pos_inputs = positive["inputs"]
    assert isinstance(pos_inputs, dict)
    assert pos_inputs["clip"] == ["13", 1]

    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["13", 0]


def test_no_lora_references_checkpoint_directly() -> None:
    """LoRA未指定時は LoraLoader を挿入せず、model/clip は checkpoint(4)を直接参照すること。"""
    params = GenerationParams(prompt="x", checkpoint="m.safetensors")
    workflow = build_text2img_workflow(params)

    assert "13" not in workflow
    ksampler = workflow["3"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["4", 0]


def test_tiled_vae_switches_decode_node() -> None:
    """tiled_vae=True で VAEDecodeTiled(tile_size付き)、False で通常 VAEDecode を使うこと。"""
    tiled = build_text2img_workflow(
        GenerationParams(prompt="x", checkpoint="m.safetensors", tiled_vae=True)
    )
    decode = tiled["8"]
    assert isinstance(decode, dict)
    assert decode["class_type"] == "VAEDecodeTiled"
    decode_inputs = decode["inputs"]
    assert isinstance(decode_inputs, dict)
    # ComfyUI の VAEDecodeTiled はこれら4つがすべて必須(欠けると 422)。公式既定値を明示する。
    assert decode_inputs["tile_size"] == 512
    assert decode_inputs["overlap"] == 64
    assert decode_inputs["temporal_size"] == 64
    assert decode_inputs["temporal_overlap"] == 8

    normal = build_text2img_workflow(
        GenerationParams(prompt="x", checkpoint="m.safetensors", tiled_vae=False)
    )
    decode_normal = normal["8"]
    assert isinstance(decode_normal, dict)
    assert decode_normal["class_type"] == "VAEDecode"
    normal_inputs = decode_normal["inputs"]
    assert isinstance(normal_inputs, dict)
    assert "tile_size" not in normal_inputs


class _HistoryFakeClient:
    """ComfyClient の最小スタブ。get_history が返す履歴JSONを制御する。"""

    def __init__(self, history: object) -> None:
        # 非dict(None等)も渡せるよう object 型で保持し、get_history でそのまま返す。
        self._history = history

    async def get_history(self, prompt_id: str) -> JsonObject:
        # 実装(result)は返り値を object として dict 判定するため、非dictでも返せるよう cast する。
        return cast(JsonObject, self._history)


def _result_service(history: object, tmp_path: Path) -> GenerationService:
    """指定履歴を返すスタブClientを持つ GenerationService を組み立てる。"""
    client = _HistoryFakeClient(history)
    return GenerationService(Settings(data_dir=tmp_path), cast(ComfyClient, client))


async def test_result_non_dict_history_is_error(tmp_path: Path) -> None:
    """get_history が非dict(None)を返した場合は state=='error' とする。"""
    service = _result_service(None, tmp_path)
    result = await service.result("pid")
    assert result.state == "error"
    assert result.images == []
    assert result.error is not None


async def test_result_missing_prompt_id_is_running(tmp_path: Path) -> None:
    """履歴に prompt_id のエントリが無ければ(キュー待ち/実行中)state=='running'。"""
    service = _result_service({"other-id": {}}, tmp_path)
    result = await service.result("pid")
    assert result.state == "running"
    assert result.images == []


async def test_result_success_with_images_is_completed(tmp_path: Path) -> None:
    """status_str=='success' かつ画像出力があれば completed で images を抽出する。"""
    history = {
        "pid": {
            "status": {"status_str": "success"},
            "outputs": {
                "9": {
                    "images": [
                        {"filename": "ICS_0001.png", "subfolder": "", "type": "output"}
                    ]
                }
            },
        }
    }
    service = _result_service(history, tmp_path)
    result = await service.result("pid")
    assert result.state == "completed"
    assert len(result.images) == 1
    image = result.images[0]
    assert image.filename == "ICS_0001.png"
    assert image.subfolder == ""
    assert image.type == "output"
    assert image.kind == "image"


def test_error_message_translates_no_face_detected() -> None:
    """InstantID の 'No face detected' はユーザー向けの日本語助言へ翻訳される(生の英語を出さない)。"""
    status = {
        "status_str": "error",
        "messages": [
            [
                "execution_error",
                {
                    "node_type": "ApplyInstantID",
                    "exception_type": "Exception",
                    "exception_message": "Reference Image: No face detected.",
                },
            ]
        ],
    }
    msg = GenerationService._error_message(status)
    assert "顔を検出できませんでした" in msg
    assert "No face detected" not in msg


def test_error_message_generic_for_unknown_errors() -> None:
    """既知パターン以外は node/type/message を連結した汎用文面のままにする。"""
    status = {
        "status_str": "error",
        "messages": [
            [
                "execution_error",
                {
                    "node_type": "KSampler",
                    "exception_type": "RuntimeError",
                    "exception_message": "out of memory",
                },
            ]
        ],
    }
    assert GenerationService._error_message(status) == "実行エラー: KSampler / RuntimeError / out of memory"


async def test_result_execution_error_is_error_with_message(tmp_path: Path) -> None:
    """status に execution_error があれば error とし、その内容を error 文面に含める。"""
    history = {
        "pid": {
            "status": {
                "status_str": "error",
                "messages": [
                    [
                        "execution_error",
                        {
                            "node_type": "KSampler",
                            "exception_type": "RuntimeError",
                            "exception_message": "out of memory",
                        },
                    ]
                ],
            },
            "outputs": {},
        }
    }
    service = _result_service(history, tmp_path)
    result = await service.result("pid")
    assert result.state == "error"
    assert result.error is not None
    # _error_message は node_type / exception_type / exception_message を結合する。
    assert "KSampler" in result.error
    assert "RuntimeError" in result.error
    assert "out of memory" in result.error
