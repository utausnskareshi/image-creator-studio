"""画像サイズ取得ユーティリティ(imagesize)のテスト。

依存を増やさず PNG/JPEG/BMP/GIF のヘッダから寸法を読めること、判定不能なデータで None を
返すことを確認する。
"""

from __future__ import annotations

import struct

from ics_backend.util.imagesize import read_image_size


def _png(width: int, height: int) -> bytes:
    """read_image_size が寸法を読める最小PNGバイト列(署名+IHDR先頭)。"""
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0d" + b"IHDR" + struct.pack(">II", width, height)


def _jpeg(width: int, height: int) -> bytes:
    """SOF0(0xC0)に height/width を持つ最小JPEGバイト列。"""
    return b"\xff\xd8" + b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + b"\x00" * 4


def _bmp(width: int, height: int) -> bytes:
    """BITMAPINFOHEADER(サイズ40)に width/height(int32)を持つ最小BMPバイト列。"""
    return b"BM" + b"\x00" * 12 + struct.pack("<I", 40) + struct.pack("<ii", width, height)


def _gif(width: int, height: int) -> bytes:
    """論理画面 width/height(uint16)を持つ最小GIFバイト列。"""
    return b"GIF89a" + struct.pack("<HH", width, height)


def test_png_size() -> None:
    assert read_image_size(_png(1024, 768)) == (1024, 768)


def test_jpeg_size() -> None:
    assert read_image_size(_jpeg(1280, 720)) == (1280, 720)


def test_jpeg_size_with_fill_byte_before_sof() -> None:
    """マーカー直前の合法な 0xFF フィルバイトを挟んでも SOF から寸法を読めること(脱調しない)。

    以前は fill(0xFF)を marker と誤読し、次マーカーのコードを長さと誤読して末尾へ飛び None を返し、
    VRAM ガード(_check_input_pixels)を素通りさせていた。その回帰を防ぐ。
    """
    data = b"\xff\xd8\xff" + b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", 720, 1280) + b"\x00" * 4
    assert read_image_size(data) == (1280, 720)


def test_jpeg_size_skips_preceding_segment() -> None:
    """SOF の前に長さ付きセグメント(APP0等)があっても、長さで飛ばして SOF に到達できること。"""
    app0 = b"\xff\xe0\x00\x06JFIF"  # マーカFFE0 + 長さ6(=2+ペイロード4B) + "JFIF"
    sof = b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", 480, 640) + b"\x00" * 4
    assert read_image_size(b"\xff\xd8" + app0 + sof) == (640, 480)


def test_bmp_size() -> None:
    assert read_image_size(_bmp(800, 600)) == (800, 600)


def test_bmp_top_down_negative_height() -> None:
    # top-down BMP は高さが負値。絶対値で正の寸法を返すこと。
    assert read_image_size(_bmp(640, -480)) == (640, 480)


def test_gif_size() -> None:
    assert read_image_size(_gif(512, 512)) == (512, 512)


def test_unknown_returns_none() -> None:
    assert read_image_size(b"not an image at all, really") is None


def test_truncated_png_returns_none() -> None:
    # 署名のみで IHDR が無いものは判定不能(None)。
    assert read_image_size(b"\x89PNG\r\n\x1a\n") is None
