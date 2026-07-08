"""各Paramsの入力バリデーション(境界・異常値)テスト。

VRAM8GB向けに付与した Field 制約と model_validator が、異常値を ValidationError で
弾くこと、公式仕様の値は受理することを確認する。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ics_backend.generation import GenerationParams
from ics_backend.inpaint import InpaintParams
from ics_backend.video import VideoParams


def test_generation_valid_defaults() -> None:
    """既定値は受理される。"""
    params = GenerationParams(prompt="x", checkpoint="c.safetensors")
    assert params.width == 1024
    assert params.batch_size == 1


def test_generation_width_too_large() -> None:
    """各辺の上限(2048)を超えると弾く。"""
    with pytest.raises(ValidationError):
        GenerationParams(prompt="x", checkpoint="c", width=4096)


def test_generation_width_not_multiple_of_8() -> None:
    """8の倍数でない解像度は model_validator で弾く。"""
    with pytest.raises(ValidationError):
        GenerationParams(prompt="x", checkpoint="c", width=1023)


def test_generation_steps_zero() -> None:
    """steps=0 は弾く。"""
    with pytest.raises(ValidationError):
        GenerationParams(prompt="x", checkpoint="c", steps=0)


def test_generation_batch_too_large() -> None:
    """batch_size 上限(4)を超えると弾く。"""
    with pytest.raises(ValidationError):
        GenerationParams(prompt="x", checkpoint="c", batch_size=5)


def test_generation_cfg_below_min() -> None:
    """cfg 下限(1.0)未満は弾く。"""
    with pytest.raises(ValidationError):
        GenerationParams(prompt="x", checkpoint="c", cfg=0.0)


def test_video_official_baseline_ok() -> None:
    """公式ベースライン(1280×704×121)は受理される。"""
    params = VideoParams(diffusion_model="m", width=1280, height=704, length=121)
    assert params.length == 121


def test_video_length_not_4n_plus_1() -> None:
    """フレーム数が 4n+1 でなければ弾く。"""
    with pytest.raises(ValidationError):
        VideoParams(diffusion_model="m", length=50)


def test_video_dim_too_large() -> None:
    """動画の各辺上限(1280)を超えると弾く。"""
    with pytest.raises(ValidationError):
        VideoParams(diffusion_model="m", width=1536)


def test_inpaint_grow_mask_too_large() -> None:
    """grow_mask 上限(256)を超えると弾く。"""
    with pytest.raises(ValidationError):
        InpaintParams(prompt="x", checkpoint="c", grow_mask=300)
