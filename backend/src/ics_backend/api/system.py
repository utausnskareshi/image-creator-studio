"""システム情報API。GPU/VRAM・CPU・RAMを返し、フロントの監視表示に使う。

VRAM 8GB 前提のアプリのため、空きVRAMはモデル選択やquant自動推奨の判断材料になる。
"""

from __future__ import annotations

import asyncio
import platform

import psutil
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..app_config import read_low_memory_mode, write_low_memory_mode
from ..config import get_settings
from ..system.gpu import query_gpus

router = APIRouter(prefix="/system", tags=["system"])

_BYTES_PER_MIB = 1024 * 1024


class GpuOut(BaseModel):
    """API出力用のGPU情報(単位: MiB)。"""

    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int


class SystemInfoOut(BaseModel):
    """OS/CPU/RAM/GPU をまとめたシステム情報。"""

    os: str
    cpu_count: int
    ram_total_mib: int
    ram_available_mib: int
    gpus: list[GpuOut]


def _to_gpu_out() -> list[GpuOut]:
    """内部のGpuInfoをAPI出力モデルへ変換する。"""
    return [
        GpuOut(
            index=g.index,
            name=g.name,
            total_mib=g.total_mib,
            used_mib=g.used_mib,
            free_mib=g.free_mib,
        )
        for g in query_gpus()
    ]


@router.get("/gpu", response_model=list[GpuOut])
async def get_gpus() -> list[GpuOut]:
    """搭載GPUのVRAM情報を返す（取得不能時は空配列）。"""
    # query_gpus は NVML の同期呼び出し(init→クエリ→shutdown)で、GPUビジー時は数百ms級に
    # ブロックしうる。フロントが定期ポーリングする前提のため、別スレッドへ退避してイベント
    # ループ(他API応答)を塞がない(engine/models と同方針)。
    return await asyncio.to_thread(_to_gpu_out)


@router.get("/info", response_model=SystemInfoOut)
async def get_info() -> SystemInfoOut:
    """OS/CPU/RAM/GPU の概況を返す。"""
    vm = psutil.virtual_memory()
    # GPU取得(NVML同期)だけは別スレッドへ退避する。psutil は軽量のためそのまま。
    gpus = await asyncio.to_thread(_to_gpu_out)
    return SystemInfoOut(
        os=f"{platform.system()} {platform.release()}",
        cpu_count=psutil.cpu_count(logical=True) or 0,
        ram_total_mib=int(vm.total) // _BYTES_PER_MIB,
        ram_available_mib=int(vm.available) // _BYTES_PER_MIB,
        gpus=gpus,
    )


class LowMemoryModeOut(BaseModel):
    """低メモリモード設定の状態。"""

    enabled: bool


class LowMemoryModeIn(BaseModel):
    """低メモリモード設定の更新。"""

    enabled: bool


@router.get("/low-memory-mode", response_model=LowMemoryModeOut)
async def get_low_memory_mode() -> LowMemoryModeOut:
    """低メモリモード(ComfyUIに --cache-none を付与)の現在の設定を返す。"""
    return LowMemoryModeOut(enabled=read_low_memory_mode(get_settings()))


@router.post("/low-memory-mode", response_model=LowMemoryModeOut)
async def set_low_memory_mode(body: LowMemoryModeIn) -> LowMemoryModeOut:
    """低メモリモードを保存する。反映には ComfyUI(エンジン)の再起動が必要。"""
    try:
        write_low_memory_mode(get_settings(), body.enabled)
    except OSError as exc:
        # 保存失敗(ディスクフル/権限等)を素の 500 で返さず、意味のあるメッセージにする。
        raise HTTPException(status_code=500, detail=f"設定の保存に失敗しました: {exc}") from exc
    return LowMemoryModeOut(enabled=body.enabled)
