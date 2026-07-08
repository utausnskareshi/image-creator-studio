"""VRAM制限ヘルパー(limits)の単体テスト。

検証するのは技術的必須条件(解像度の8の倍数・Wanの4n+1)のみ。
各辺/フレーム数の上限値そのものは Params の Field 側で担保するためここでは見ない。
"""

from __future__ import annotations

import pytest

from ics_backend.limits import validate_image_resolution, validate_video_resolution


def test_image_resolution_multiple_of_8_ok() -> None:
    """8の倍数なら例外を出さない。"""
    validate_image_resolution(1024, 768)


def test_image_resolution_not_multiple_raises() -> None:
    """8の倍数でない辺は弾く。"""
    with pytest.raises(ValueError, match="8の倍数"):
        validate_image_resolution(1023, 768)


def test_video_official_baseline_ok() -> None:
    """公式ベースライン(1280×704×121)は通る。"""
    validate_video_resolution(1280, 704, 121)


def test_video_length_must_be_4n_plus_1() -> None:
    """フレーム数が 4n+1 でなければ弾く。"""
    with pytest.raises(ValueError, match="4n"):
        validate_video_resolution(704, 480, 50)


def test_video_resolution_not_multiple_raises() -> None:
    """動画の辺も8の倍数でなければ弾く。"""
    with pytest.raises(ValueError, match="8の倍数"):
        validate_video_resolution(700, 480, 49)


def test_video_volume_cap_rejects_oversized_combo() -> None:
    """各軸は上限内でも、総量(width×height×length)が8GB上限を超える組合せは弾く。"""
    # 1280×1280×121 は各軸上限内・8の倍数・4n+1 だが、公式ベースライン体積の約1.8倍で 8GB を超える。
    with pytest.raises(ValueError, match="合計が大きすぎます"):
        validate_video_resolution(1280, 1280, 121)
