"""画像バイト列から寸法(幅・高さ)を読み取る軽量ユーティリティ。

Pillow 等の重い依存を入れず、PNG/JPEG/WEBP/BMP/GIF のヘッダのみを解析して (width, height)
を得る(いずれもファイル選択が受理する形式)。入力画像のサイズ検証(VRAM保護)に用いる。
判定できない形式・壊れたデータは None を返し、呼び出し側は「判定不能なら通す(ComfyUI側に
委ねる)」方針とする。
"""

from __future__ import annotations

import struct


def read_image_size(data: bytes) -> tuple[int, int] | None:
    """画像バイト列から (width, height) を返す。判定不能なら None。"""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        # PNG: 先頭の IHDR チャンクに width/height(各4バイト・ビッグエンディアン)
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if len(data) >= 4 and data[:3] == b"\xff\xd8\xff":
        return _read_jpeg_size(data)
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _read_webp_size(data)
    if len(data) >= 22 and data[:2] == b"BM":
        return _read_bmp_size(data)
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        # GIF: 論理画面の width/height(各uint16・リトルエンディアン)がバイト6..10。
        width, height = struct.unpack("<HH", data[6:10])
        return width, height
    return None


def _read_jpeg_size(data: bytes) -> tuple[int, int] | None:
    """JPEG の SOF マーカーから寸法を読む。

    JPEG 仕様(ITU-T T.81)ではマーカー直前に任意個の 0xFF フィルバイトを置ける。また SOI/EOI/RSTn/
    TEM は長さフィールドを持たない(スタンドアロン)。これらを考慮しないと、フィルバイトを SOF 誤判定
    したり次マーカーのコードを長さと誤読して脱調し、正しい寸法を返せず None になる(→ VRAM ガードが
    素通りする)。フィルバイトはスキップ、スタンドアロンは2バイト進める、通常セグメントは長さで飛ばす。
    """
    index = 2
    length = len(data)
    while index + 1 < length:
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        # 0xFF フィルバイト: マーカー直前に任意個置ける。1バイトだけ進めて実マーカーを探す。
        if marker == 0xFF:
            index += 1
            continue
        # スタンドアロンマーカー(長さ無し): TEM(0x01)/RSTn(0xD0..0xD7)/SOI(0xD8)/EOI(0xD9)。
        if marker == 0x01 or 0xD0 <= marker <= 0xD9:
            index += 2
            continue
        # SOF0..SOF15(0xC0..0xCF)が寸法を持つ。0xC4(DHT)/0xC8(JPG)/0xCC(DAC)は除く。
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if index + 9 > length:
                break
            height, width = struct.unpack(">HH", data[index + 5 : index + 9])
            return width, height
        # その他のセグメント: 2バイト長を読んで飛ばす。
        if index + 4 > length:
            break
        seg_len = struct.unpack(">H", data[index + 2 : index + 4])[0]
        if seg_len < 2:
            break  # 不正な長さ(最小2)。無限ループを避けて打ち切る。
        index += 2 + seg_len
    return None


def _read_webp_size(data: bytes) -> tuple[int, int] | None:
    """WEBP(VP8 / VP8L / VP8X)から寸法を読む。"""
    fmt = data[12:16]
    if fmt == b"VP8 " and len(data) >= 30:
        # ロッシー: 0x9d012a の後に width/height(各14bit)
        width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return width, height
    if fmt == b"VP8L" and len(data) >= 25:
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    if fmt == b"VP8X" and len(data) >= 30:
        width = (int.from_bytes(data[24:27], "little") & 0xFFFFFF) + 1
        height = (int.from_bytes(data[27:30], "little") & 0xFFFFFF) + 1
        return width, height
    return None


def _read_bmp_size(data: bytes) -> tuple[int, int] | None:
    """BMP のヘッダから寸法を読む(DIBヘッダのサイズで形式を判別する)。"""
    header_size = struct.unpack("<I", data[14:18])[0]
    if header_size >= 40 and len(data) >= 26:
        # BITMAPINFOHEADER 以降: width/height は int32(top-down BMP は高さが負値になりうる)。
        width, height = struct.unpack("<ii", data[18:26])
        return abs(width), abs(height)
    if header_size == 12 and len(data) >= 22:
        # 旧 BITMAPCOREHEADER: width/height は uint16。
        width, height = struct.unpack("<HH", data[18:22])
        return width, height
    return None
