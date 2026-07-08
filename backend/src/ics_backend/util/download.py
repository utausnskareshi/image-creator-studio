"""HTTPダウンロードのレジューム対応ユーティリティ。

大容量ファイルのダウンロードを「中断に強く」「メモリ効率よく」行うための共通関数を提供する。

設計の要点:
- ストリーミング保存: レスポンス全体をメモリに載せず、逐次 .part ファイルへ書き出す。
- レジューム: 既存の .part サイズを開始位置として ``Range`` ヘッダを付与する。
  サーバが 206(Partial Content)を返せば続きへ追記し、200 を返す(=Range非対応。
  GitHub の動的生成zip等)場合は先頭から取り直す。
- リトライ: ネットワーク起因の失敗時は指数バックオフで再試行する。.part を保持するため、
  再試行は常に「続きから」再開される。
- 原子的確定: 完了時に .part を目的パスへ rename し、中途半端なファイルを残さない。

ダウンロード元(GitHub release / GitHub archive zip / 直接URL のモデル等)に依らず同一手順で
扱える。HuggingFace のモデル本体は huggingface_hub(hf_xet)経由で取得するため、本ユーティリティは
主に bootstrap 用zipと url ソースのモデルで使用する。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

import aiofiles
import httpx

logger = logging.getLogger(__name__)

# 1MiB ごとに読み出す(メモリ使用量と書き込み回数のバランス)。
_CHUNK_SIZE = 1024 * 1024
# 再試行の既定回数と、指数バックオフの基準秒・上限秒。
_DEFAULT_MAX_RETRIES = 5
_BACKOFF_BASE_SECONDS = 1.0
_BACKOFF_MAX_SECONDS = 30.0

# 進捗コールバック: 現ファイルでこれまでに保存済みの累積バイト数を受け取る。
ProgressCallback = Callable[[int], None]


class DownloadError(RuntimeError):
    """ダウンロードがリトライを尽くしても完了しなかったことを表す。"""


class _ResumeNotSatisfiable(DownloadError):
    """既存 .part の開始位置がサーバのファイルサイズ以上(416)。過大/破損の .part を捨てて取り直す。"""


async def download_with_resume(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    *,
    progress_cb: ProgressCallback | None = None,
    expected_size: int | None = None,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    chunk_size: int = _CHUNK_SIZE,
) -> None:
    """url を dest へダウンロードする(レジューム・リトライ付き)。

    Args:
        client: 使い回す httpx クライアント(follow_redirects=True 推奨)。
        url: ダウンロード元URL。
        dest: 保存先の最終パス。途中は ``<dest>.part`` に書き、完了時に rename する。
        progress_cb: 累積保存バイト数を通知するコールバック(任意)。
        expected_size: 正確な合計バイト数が分かっている場合に指定すると完了時に検証する。
            概算値(カタログの size_mb 等)は不一致を招くため渡さないこと。
        max_retries: 最大試行回数(初回を含む)。
        chunk_size: ストリーミング読み出しの単位(バイト)。

    Raises:
        DownloadError: 全試行が失敗した、または完了サイズが expected_size と一致しない場合。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    last_error: Exception | None = None
    for attempt in range(max_retries):
        # 既存の部分ファイルがあればその続きから(=レジューム開始位置)。
        resume_pos = part.stat().st_size if part.exists() else 0
        try:
            await _stream_to_part(
                client,
                url,
                part,
                resume_pos,
                progress_cb=progress_cb,
                chunk_size=chunk_size,
            )
            final_size = part.stat().st_size
            if expected_size is not None and final_size != expected_size:
                # 不完全/破損の可能性。.part を捨てて次試行で取り直す。
                part.unlink(missing_ok=True)
                raise DownloadError(
                    f"サイズ不一致: {dest.name} (期待={expected_size}, 実際={final_size})"
                )
            part.replace(dest)  # 原子的に確定(同一ボリューム上の rename)
            return
        except _ResumeNotSatisfiable as exc:
            # 過大/破損した .part が原因。破棄して次試行で先頭から取り直す(バックオフ不要)。
            part.unlink(missing_ok=True)
            last_error = exc
            if attempt + 1 >= max_retries:
                break
            continue
        except (httpx.HTTPError, OSError, DownloadError) as exc:
            last_error = exc
            if attempt + 1 >= max_retries:
                break
            backoff = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_MAX_SECONDS)
            logger.warning(
                "ダウンロード失敗 (%d/%d): %s — %.1f秒後に再試行します",
                attempt + 1,
                max_retries,
                url,
                backoff,
            )
            await asyncio.sleep(backoff)

    raise DownloadError(f"ダウンロードに失敗しました: {url}") from last_error


def _content_range_start(value: str | None) -> int | None:
    """Content-Range(例 "bytes 500-1023/2048")の開始オフセットを返す(解析不能は None)。"""
    if not value:
        return None
    try:
        spec = value.strip().split(" ", 1)[1]  # "500-1023/2048"
        return int(spec.split("-", 1)[0].strip())
    except (IndexError, ValueError):
        return None


async def _stream_to_part(
    client: httpx.AsyncClient,
    url: str,
    part: Path,
    resume_pos: int,
    *,
    progress_cb: ProgressCallback | None,
    chunk_size: int,
) -> None:
    """1回分の取得を行い、part へストリーミング書き込みする。

    サーバ応答に応じて、続きへの追記(206)か先頭からの書き直し(200)かを切り替える。
    """
    headers: dict[str, str] = {}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    async with client.stream("GET", url, headers=headers) as resp:
        # 416(Range Not Satisfiable): 開始位置がファイルサイズ以上のとき返る。完了済みなら既に
        # dest へ rename され .part は残らないため、.part が残ったままの 416 は過大/破損した .part が
        # 原因。破棄して先頭から取り直す(壊れた .part をそのまま確定させない)。
        if resp.status_code == httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE:
            # ストリーム保持中に disk I/O はしない。.part の破棄は呼び出し側(retryループ)で行う。
            raise _ResumeNotSatisfiable(
                "レジューム位置が不正(.part が過大)なため先頭から取得し直します"
            )
        resp.raise_for_status()

        # 206 かつ再開位置あり → 追記(続きから)。ただしサーバ/中継が Range を無視して先頭(bytes 0-)
        # から返しつつ 206 を返す実装があり、その場合に無条件追記すると既存 .part の後ろに本文全体を
        # 継ぎ足した壊れたファイルになる(url ソースは sha256/サイズ検証が無く確定してしまう)。
        # Content-Range の開始位置が resume_pos と一致するときのみ追記し、不一致/欠落なら先頭から
        # 書き直す(200 と同じ扱い)。
        resuming = (
            resp.status_code == httpx.codes.PARTIAL_CONTENT
            and resume_pos > 0
            and _content_range_start(resp.headers.get("content-range")) == resume_pos
        )
        if resuming:
            written = resume_pos
            file_cm = aiofiles.open(part, "ab")
        else:
            written = 0
            file_cm = aiofiles.open(part, "wb")

        if progress_cb is not None:
            progress_cb(written)
        async with file_cm as fp:
            async for chunk in resp.aiter_bytes(chunk_size=chunk_size):
                await fp.write(chunk)
                written += len(chunk)
                if progress_cb is not None:
                    progress_cb(written)
