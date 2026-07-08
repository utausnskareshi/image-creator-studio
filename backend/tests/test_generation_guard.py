"""生成サービスの排他制御・入力サイズ制限のテスト(ネットワーク非依存)。

ComfyClient を最小スタブに差し替え、実行中なら EngineBusyError(=409)、
過大な入力画像なら InputValidationError(=422)になることを確認する。
"""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import cast

import pytest

from ics_backend.comfy.client import ComfyClient, JsonObject
from ics_backend.config import Settings
from ics_backend.errors import EngineBusyError, InputValidationError
from ics_backend.generation import GenerationParams, GenerationService
from ics_backend.inpaint import InpaintParams
from ics_backend.upscale import UpscaleParams


class _FakeClient:
    """ComfyClient の最小スタブ(キュー状態と投入記録を制御する)。"""

    def __init__(self, queue: JsonObject | None = None) -> None:
        self._queue: JsonObject = (
            queue if queue is not None else {"queue_running": [], "queue_pending": []}
        )
        self.submitted: list[JsonObject] = []

    async def get_queue(self) -> JsonObject:
        return self._queue

    async def queue_prompt(self, workflow: JsonObject, client_id: str) -> str:
        self.submitted.append(workflow)
        return "test-prompt-id"

    async def upload_image(self, filename: str, data: bytes) -> str:
        return filename


def _service(client: _FakeClient, tmp_path: Path) -> GenerationService:
    return GenerationService(Settings(data_dir=tmp_path), cast(ComfyClient, client))


class _QueueReflectingClient:
    """get_queue が制御を譲り、投入状況(queue_running)を反映するスタブ(直列化テスト用)。"""

    def __init__(self) -> None:
        self.submitted: list[JsonObject] = []

    async def get_queue(self) -> JsonObject:
        # スナップショットは await の「前」に確定する。後で取ると、先行タスクが sleep 復帰後に
        # 投入(append)まで同期で進むため後続の観測が必ず投入後になり、ロックを除去した回帰でも
        # 片方が Busy になってテストが通ってしまう(=回帰を検出できない)。前に取れば、ロックが
        # 無い場合に両タスクが「空キュー」を観測して両方投入され(submitted=2)、確実に失敗する。
        snapshot: JsonObject = {
            "queue_running": [["job"] for _ in self.submitted],
            "queue_pending": [],
        }
        # 制御を譲る(ロックが無ければここで後続タスクが割り込み、同じ空キューを観測する)。
        await asyncio.sleep(0)
        return snapshot

    async def queue_prompt(self, workflow: JsonObject, client_id: str) -> str:
        self.submitted.append(workflow)
        await asyncio.sleep(0)
        return "test-prompt-id"

    async def upload_image(self, filename: str, data: bytes) -> str:
        return filename


def _png(width: int, height: int) -> bytes:
    """read_image_size が寸法を読める最小PNGバイト列。"""
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0d" + b"IHDR" + struct.pack(">II", width, height)


def _jpeg(width: int, height: int) -> bytes:
    """read_image_size が寸法を読める最小JPEGバイト列(SOI+SOF0)。

    EXIF Orientation を「持ちうる形式」の入力を再現するために使う(実際の Orientation タグは不要。
    マスク検証は形式が JPEG/WebP かどうかで反転比の許容を切り替えるため)。
    """
    return (
        b"\xff\xd8"  # SOI
        + b"\xff\xc0"  # SOF0 マーカー
        + struct.pack(">H", 11)  # セグメント長(ダミー)
        + b"\x08"  # ビット精度
        + struct.pack(">HH", height, width)
        + b"\x00\x00"  # パーサの長さ条件(index+9 < len)を満たすパディング
    )


async def test_submit_when_idle_ok(tmp_path: Path) -> None:
    """キューが空なら投入できる。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_text2img(
        GenerationParams(prompt="x", checkpoint="c.safetensors")
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1


async def test_submit_rejected_when_running(tmp_path: Path) -> None:
    """実行中ジョブがあれば EngineBusyError で拒否し、投入しない。"""
    client = _FakeClient(queue={"queue_running": [["job"]], "queue_pending": []})
    service = _service(client, tmp_path)
    with pytest.raises(EngineBusyError):
        await service.submit_text2img(GenerationParams(prompt="x", checkpoint="c"))
    assert len(client.submitted) == 0


async def test_submit_rejected_when_pending(tmp_path: Path) -> None:
    """キュー待ちジョブがあっても拒否する。"""
    client = _FakeClient(queue={"queue_running": [], "queue_pending": [["job"]]})
    service = _service(client, tmp_path)
    with pytest.raises(EngineBusyError):
        await service.submit_text2img(GenerationParams(prompt="x", checkpoint="c"))


async def test_concurrent_submits_are_serialized(tmp_path: Path) -> None:
    """同時投入は _submit_lock で直列化され、片方のみ成功・他方は EngineBusyError になること。

    _submit_lock を外すと2件とも空キューを観測して両方投入され(8GBで2ジョブ同時=OOMリスク)、
    本テストが失敗する(直列化の回帰検出)。get_queue は制御を譲り投入状況を反映する。
    """
    client = _QueueReflectingClient()
    service = GenerationService(Settings(data_dir=tmp_path), cast(ComfyClient, client))
    results = await asyncio.gather(
        service.submit_text2img(GenerationParams(prompt="a", checkpoint="c.safetensors")),
        service.submit_text2img(GenerationParams(prompt="b", checkpoint="c.safetensors")),
        return_exceptions=True,
    )
    busy = [r for r in results if isinstance(r, EngineBusyError)]
    ok = [r for r in results if isinstance(r, str)]
    assert len(ok) == 1, results
    assert len(busy) == 1, results
    # 直列化により実際の投入(queue_prompt)は1件のみ。
    assert len(client.submitted) == 1


async def test_img2img_accepts_camera_photo(tmp_path: Path) -> None:
    """img2img はスマホ/デジカメ相当の高解像度写真(12MP)を受け入れる。

    img2img はWF内で1MPへ縮小されるため、入力寸法は生成解像度を駆動しない。デコード保護上限
    (INPUT_DECODE_MAX_PIXELS=67MP)を upscale 等の 4MP と取り違えて通常写真を誤拒否する回帰を防ぐ。
    """
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_img2img(
        GenerationParams(prompt="x", checkpoint="c.safetensors"),
        "photo.png",
        _png(4032, 3024),  # 12.2MP(一般的なスマホ写真)
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1


async def test_img2img_rejects_pathological_input(tmp_path: Path) -> None:
    """img2img もデコード保護上限(67MP)を超える病的な巨大画像は投入前に拒否する。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    with pytest.raises(InputValidationError):
        await service.submit_img2img(
            GenerationParams(prompt="x", checkpoint="c.safetensors"),
            "huge.png",
            _png(10000, 8000),  # 80MP > 67MP(デコード保護上限)
        )
    assert len(client.submitted) == 0


async def test_upscale_rejects_oversized_input(tmp_path: Path) -> None:
    """アップスケールの入力が上限(2048×2048)を超えると InputValidationError。"""
    service = _service(_FakeClient(), tmp_path)
    big = _png(3000, 3000)  # 9MP > 4MP
    with pytest.raises(InputValidationError):
        await service.submit_upscale(UpscaleParams(upscale_model="m.pth"), "big.png", big)


async def test_upscale_accepts_normal_input(tmp_path: Path) -> None:
    """上限内の入力は通る。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_upscale(
        UpscaleParams(upscale_model="m.pth"), "ok.png", _png(1024, 1024)
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1


async def test_removebg_rejects_oversized_input(tmp_path: Path) -> None:
    """背景除去の入力が上限(INPUT_MAX_PIXELS)を超えると InputValidationError で拒否し、投入しない。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    big = _png(3000, 3000)  # 9MP > 上限(4MP)
    with pytest.raises(InputValidationError):
        await service.submit_removebg("big.png", big)
    # 過大入力は先頭の _check_input_pixels で弾かれるため、ワークフローは投入されない。
    assert len(client.submitted) == 0


async def test_inpaint_rejects_oversized_input(tmp_path: Path) -> None:
    """インペイントの入力画像が上限を超えると InputValidationError で拒否し、投入しない。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    big = _png(3000, 3000)  # 9MP > 上限(4MP)
    with pytest.raises(InputValidationError):
        await service.submit_inpaint(
            InpaintParams(prompt="x", checkpoint="c.safetensors"),
            "big.png",
            big,
            "mask.png",
            _png(3000, 3000),
        )
    # 入力ピクセル検証は投入(queue_prompt)より前に行われるため、投入は発生しない。
    assert len(client.submitted) == 0


async def test_inpaint_rejects_mismatched_mask_aspect(tmp_path: Path) -> None:
    """マスクの縦横比が画像と大きく異なると InputValidationError で拒否し、投入しない。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    with pytest.raises(InputValidationError):
        await service.submit_inpaint(
            InpaintParams(prompt="x", checkpoint="c.safetensors"),
            "image.png",
            _png(1024, 1024),
            "mask.png",
            _png(512, 768),  # 縦横比が画像(1:1)と大きく異なる
        )
    assert len(client.submitted) == 0


async def test_inpaint_accepts_same_aspect_mask(tmp_path: Path) -> None:
    """同一比率(解像度違い)のマスクは許容する(ComfyUIが整合的にリサイズするため)。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_inpaint(
        InpaintParams(prompt="x", checkpoint="c.safetensors"),
        "image.png",
        _png(1024, 1024),
        "mask.png",
        _png(512, 512),  # 同一比率(1:1)・低解像度は許容
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1


async def test_inpaint_rejects_oversized_mask(tmp_path: Path) -> None:
    """マスクが入力ピクセル上限を超えると InputValidationError で拒否し、投入しない。"""
    client = _FakeClient()
    service = _service(client, tmp_path)
    with pytest.raises(InputValidationError):
        await service.submit_inpaint(
            InpaintParams(prompt="x", checkpoint="c.safetensors"),
            "image.png",
            _png(1024, 1024),
            "mask.png",
            _png(3000, 3000),  # 9MP > 上限(4MP)。画像側と同様に弾く
        )
    assert len(client.submitted) == 0


async def test_inpaint_accepts_transposed_mask_for_jpeg(tmp_path: Path) -> None:
    """JPEG入力に対する縦横入れ替え(逆比率)マスクを許容する。

    EXIF Orientation を持つ写真(JPEG/WebP)は ComfyUI 側で回転されるため、表示どおりの向きで
    作った縦横入れ替えマスクが正しい場合がある。これを誤って弾かないことを固定する。
    """
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_inpaint(
        InpaintParams(prompt="x", checkpoint="c.safetensors"),
        "image.jpg",
        _jpeg(2048, 1536),  # 3:2 横(約3.1MP)・EXIF回転を持ちうる形式
        "mask.png",
        _png(1536, 2048),  # 2:3 縦(逆比率)= 回転後に一致
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1


async def test_inpaint_rejects_transposed_mask_for_png(tmp_path: Path) -> None:
    """PNG入力に対する縦横入れ替え(逆比率)マスクは拒否する。

    PNG には EXIF Orientation が無く ComfyUI 側でも回転されないため、逆比率マスクが正しくなる
    ケースは無い(90度違いの誤マスクが引き伸ばされ、意図しない領域が静かに再生成される)。
    JPEG限定の救済(上のテスト)が PNG まで素通ししないことを固定する。
    """
    client = _FakeClient()
    service = _service(client, tmp_path)
    with pytest.raises(InputValidationError):
        await service.submit_inpaint(
            InpaintParams(prompt="x", checkpoint="c.safetensors"),
            "image.png",
            _png(1536, 1024),  # 3:2 横(EXIF回転なし形式)
            "mask.png",
            _png(1024, 1536),  # 2:3 縦(逆比率)= PNG では正当化されない
        )
    assert len(client.submitted) == 0


async def test_inpaint_accepts_transposed_mask_for_jpeg_mask(tmp_path: Path) -> None:
    """PNG画像でもマスクが回転しうる形式(JPEG)なら縦横入れ替えマスクを許容する。

    ComfyUI の LoadImageMask はマスク側にも exif_transpose を適用するため、回転JPEGマスクは
    読込後に画像と一致しうる。救済判定を画像側の形式だけで行うとこの正当な組合せを誤拒否する
    (その回帰を防ぐ)。画像・マスクのどちらかが回転しうる形式なら反転比を許容する。
    """
    client = _FakeClient()
    service = _service(client, tmp_path)
    prompt_id = await service.submit_inpaint(
        InpaintParams(prompt="x", checkpoint="c.safetensors"),
        "image.png",
        _png(1000, 2000),  # 1:2 縦(回転なし形式)
        "mask.jpg",
        _jpeg(2000, 1000),  # 2:1(逆比率)・回転しうる形式のマスク = 回転後に一致
    )
    assert prompt_id == "test-prompt-id"
    assert len(client.submitted) == 1
