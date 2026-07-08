"""GPU / VRAM 情報の取得。

NVIDIA Management Library(NVML) を nvidia-ml-py 経由で利用する。
GPUやドライバが無い環境でも例外を投げず、空リストや None を返して呼び出し側が
グレースフルに扱えるようにする（8GB VRAM前提だが環境差を吸収する）。
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 1MiB のバイト数
_BYTES_PER_MIB = 1024 * 1024


@dataclass(frozen=True)
class GpuInfo:
    """単一GPUのVRAM情報（単位: MiB）。"""

    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int


def query_gpus() -> list[GpuInfo]:
    """搭載GPUのVRAM情報を取得する。

    NVMLが使えない（GPU無し/ドライバ無し/ライブラリ未導入）場合は空リストを返す。

    Returns:
        GPUごとの情報リスト。取得不能時は空リスト。
    """
    try:
        import pynvml  # nvidia-ml-py が提供するモジュール
    except ImportError:
        logger.warning("nvidia-ml-py が見つからないためGPU情報を取得できません")
        return []

    results: list[GpuInfo] = []
    try:
        pynvml.nvmlInit()
        device_count = int(pynvml.nvmlDeviceGetCount())
        for index in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            # ドライバのバージョンにより str / bytes が返るため両対応
            name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            results.append(
                GpuInfo(
                    index=index,
                    name=name,
                    total_mib=int(mem.total) // _BYTES_PER_MIB,
                    used_mib=int(mem.used) // _BYTES_PER_MIB,
                    free_mib=int(mem.free) // _BYTES_PER_MIB,
                )
            )
    except Exception as exc:  # NVMLError等。詳細をログに残して空で返す
        logger.warning("GPU情報の取得に失敗しました: %s", exc)
        return []
    finally:
        # シャットダウン失敗は致命的でないため無視する
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()

    return results


def primary_gpu() -> GpuInfo | None:
    """主GPU(index=0)の情報を返す。取得できなければ None。"""
    gpus = query_gpus()
    return gpus[0] if gpus else None
