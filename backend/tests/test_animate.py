"""パラパラ動画(AnimateDiff+AnimateLCM)のワークフロー組み立てのテスト(ComfyUI実体に依存しない)。"""

from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import ValidationError

from ics_backend.animate import FlipbookGenParams, build_animatediff_workflow


def test_gen_params_frame_bounds() -> None:
    # 正常(8〜16。AnimateLCM の学習長16をスイートスポット上限とする)
    FlipbookGenParams(prompt="x", checkpoint="m.safetensors", frames=16)
    with pytest.raises(ValidationError):
        FlipbookGenParams(prompt="x", checkpoint="m.safetensors", frames=4)  # < 最小8
    with pytest.raises(ValidationError):
        FlipbookGenParams(prompt="x", checkpoint="m.safetensors", frames=17)  # > 最大16(学習長超で劣化)
    with pytest.raises(ValidationError):
        FlipbookGenParams(prompt="x", checkpoint="m.safetensors", frames=64)


def test_workflow_uses_animatelcm_and_lcm_sampler() -> None:
    params = FlipbookGenParams(
        prompt="a cat walking",
        negative_prompt="bad",
        checkpoint="toonyou.safetensors",
        frames=16,
        steps=8,
        cfg=1.8,
        seed=123,
    )
    wf = cast("dict[str, Any]", build_animatediff_workflow(params))

    # SD1.5 チェックポイント
    assert wf["4"]["class_type"] == "CheckpointLoaderSimple"
    assert wf["4"]["inputs"]["ckpt_name"] == "toonyou.safetensors"
    # AnimateLCM の LCM LoRA を model/clip 双方(checkpoint=4 由来)へ強度1.0で適用
    assert wf["13"]["class_type"] == "LoraLoader"
    assert wf["13"]["inputs"]["lora_name"] == "AnimateLCM_sd15_t2v_lora.safetensors"
    assert wf["13"]["inputs"]["strength_model"] == 1.0
    assert wf["13"]["inputs"]["strength_clip"] == 1.0
    assert wf["13"]["inputs"]["model"] == ["4", 0]
    assert wf["13"]["inputs"]["clip"] == ["4", 1]
    # プロンプトのエンコードは LoRA 適用後の clip([13,1]) を使う(LCM LoRA の clip 効果を反映する)。
    assert wf["6"]["inputs"]["clip"] == ["13", 1]
    assert wf["7"]["inputs"]["clip"] == ["13", 1]
    # AnimateDiff Gen1 ローダー + AnimateLCM 用 beta_schedule + モーションモジュール
    assert wf["20"]["class_type"] == "ADE_AnimateDiffLoaderGen1"
    assert wf["20"]["inputs"]["beta_schedule"] == "lcm"
    assert wf["20"]["inputs"]["model_name"] == "AnimateLCM_sd15_t2v.ckpt"
    assert wf["20"]["inputs"]["model"] == ["13", 0]
    # コマ数 -> batch_size、解像度は512×512固定
    assert wf["5"]["class_type"] == "EmptyLatentImage"
    assert wf["5"]["inputs"]["batch_size"] == 16
    assert wf["5"]["inputs"]["width"] == 512
    assert wf["5"]["inputs"]["height"] == 512
    # KSampler は LCM サンプラ / sgm_uniform、モデルは AnimateDiff ローダー出力
    assert wf["3"]["class_type"] == "KSampler"
    assert wf["3"]["inputs"]["sampler_name"] == "lcm"
    assert wf["3"]["inputs"]["scheduler"] == "sgm_uniform"
    assert wf["3"]["inputs"]["model"] == ["20", 0]
    assert wf["3"]["inputs"]["seed"] == 123
    # デコードは標準 VAEDecode(VRAM適応バッチ分割＋OOM自動フォールバックを内蔵)。
    assert wf["8"]["class_type"] == "VAEDecode"
    # 連番PNG保存(ffmpegで連結する)
    assert wf["9"]["class_type"] == "SaveImage"
    assert wf["9"]["inputs"]["filename_prefix"] == "ICS_flipbook"
