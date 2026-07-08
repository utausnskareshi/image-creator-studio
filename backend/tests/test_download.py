"""download_with_resume の単体テスト(ネットワーク非依存)。

httpx.MockTransport を使い、200全取得 / 206レジューム継続 / Range無視時の頭から /
リトライ成功 / サイズ検証 / 進捗通知 の各挙動を検証する。実ネットワークには接続しない。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

from ics_backend.util.download import DownloadError, download_with_resume

# 決定的な16KiBのテストデータ(0..255 を繰り返す)。
_FULL = bytes(range(256)) * 64
_URL = "https://example.test/file.bin"


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """リトライのバックオフ待ちを無効化してテストを高速化する。"""

    async def _instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr("ics_backend.util.download.asyncio.sleep", _instant)


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    """指定ハンドラを使うモックトランスポート付きクライアントを返す。"""
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_full_download_200(tmp_path: Path) -> None:
    """初回・Rangeなしで全体を取得し、.part を残さず確定する。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_FULL)

    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL
    assert not dest.with_name("file.bin.part").exists()


async def test_resume_206_continues(tmp_path: Path) -> None:
    """既存 .part がある場合、Range で続きから取得して結合する。"""

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        assert rng is not None, "再開時は Range ヘッダが付くこと"
        start = int(rng.removeprefix("bytes=").split("-")[0])
        body = _FULL[start:]
        headers = {"Content-Range": f"bytes {start}-{len(_FULL) - 1}/{len(_FULL)}"}
        return httpx.Response(206, content=body, headers=headers)

    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(_FULL[:5000])  # 途中まで取得済みを再現

    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL


async def test_server_ignores_range_restarts(tmp_path: Path) -> None:
    """サーバが Range を無視して 200 を返す場合、先頭から取り直す。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_FULL)  # 常に全体・200

    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(b"STALE-PARTIAL-DATA")  # 不整合な部分データ

    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL  # 古い .part が混ざらず正しい全体になる


async def test_resume_206_wrong_content_range_restarts(tmp_path: Path) -> None:
    """206 だが Content-Range が要求 Range と不一致(先頭0-)なら、追記せず先頭から書き直す。

    Range を無視して先頭(bytes 0-)から本文を返しつつ 206 を返すサーバ/中継に対し、無条件に
    追記すると既存 .part の後ろへ本文全体を継ぎ足した壊れたファイルになる(url ソースは sha256/
    サイズ検証が無く確定してしまう)。開始位置不一致を検出して先頭から書き直すことを固定する。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        # Range 要求を無視し、常に先頭(bytes 0-)から全体を 206 で返す。
        headers = {"Content-Range": f"bytes 0-{len(_FULL) - 1}/{len(_FULL)}"}
        return httpx.Response(206, content=_FULL, headers=headers)

    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(b"STALE-PARTIAL-DATA")  # 途中データ

    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL  # 追記されず正しい全体になる


async def test_retry_then_success(tmp_path: Path) -> None:
    """一時的なネットワークエラーをリトライで乗り越えて成功する。"""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("一時的な接続失敗", request=request)
        return httpx.Response(200, content=_FULL)

    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL
    assert calls["n"] == 3


async def test_size_mismatch_raises(tmp_path: Path) -> None:
    """expected_size と一致しない場合は DownloadError を送出し、成果物を残さない。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_FULL)

    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        with pytest.raises(DownloadError):
            await download_with_resume(
                client, _URL, dest, expected_size=len(_FULL) + 1, max_retries=2
            )

    assert not dest.exists()
    assert not dest.with_name("file.bin.part").exists()


async def test_progress_callback_is_monotonic(tmp_path: Path) -> None:
    """進捗コールバックは単調増加し、最終的に全体サイズを報告する。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_FULL)

    seen: list[int] = []
    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest, progress_cb=seen.append)

    assert seen[-1] == len(_FULL)
    assert seen == sorted(seen)


async def test_over_sized_part_416_then_restarts(tmp_path: Path) -> None:
    """過大な .part がある場合、Range 要求への 416 を受けて破棄し、先頭から取り直す。

    事前に「実データより大きい」.part を作る。この .part を開始位置とする Range 要求には
    サーバが 416(Range Not Satisfiable)を返し、次試行は Range 無しの 200 で全体を返す。
    最終的に dest が正しい内容で確定し、過大な .part がそのまま確定されないことを確認する。
    """
    # 実データ(_FULL: 16KiB)より大きい過大な部分ファイルを再現する。
    part = tmp_path / "file.bin.part"
    part.write_bytes(b"X" * (len(_FULL) + 1024))  # 過大 .part

    def handler(request: httpx.Request) -> httpx.Response:
        # Range 有りの要求(=過大 .part を起点とする初回)には 416 を返す。
        if request.headers.get("range") is not None:
            return httpx.Response(416, content=b"")
        # Range 無しの要求(=破棄後の取り直し)には 200 で全体を返す。
        return httpx.Response(200, content=_FULL)

    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    # 過大 .part は確定されず、正しい全体が dest に書かれ、.part は残らない。
    assert dest.read_bytes() == _FULL
    assert not part.exists()


async def test_206_resume_via_range_branch(tmp_path: Path) -> None:
    """range ヘッダ分岐のハンドラで、206 レジュームが続きを取得して完成する。

    途中まで書いた .part に対し、サーバは Range 要求へ 206 で「続き」だけを返す。
    公開関数の観測可能な結果(dest の最終内容)で正しく結合されることを確認する。
    """
    prefix_len = 5000  # 途中まで取得済みのバイト数

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        # 途中まで書いた .part があるため、必ず Range 付きで再開されるはず。
        assert rng is not None, "再開時は Range ヘッダが付くこと"
        start = int(rng.removeprefix("bytes=").split("-")[0])
        assert start == prefix_len, "既存 .part のサイズを開始位置とすること"
        body = _FULL[start:]  # 続き分のみを返す
        headers = {"Content-Range": f"bytes {start}-{len(_FULL) - 1}/{len(_FULL)}"}
        return httpx.Response(206, content=body, headers=headers)

    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(_FULL[:prefix_len])

    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL
    assert not dest.with_name("file.bin.part").exists()


async def test_retry_resumes_from_partial_with_range(tmp_path: Path) -> None:
    """ストリーム途中失敗で .part が残り、リトライは Range で「続きから」再開すること。

    レジュームの核心(リトライは常に .part の続きから再開)を固定する。1回目はボディを途中まで
    返して ReadError で中断し .part に部分データを残す。2回目は .part サイズを開始位置とする
    Range 要求に 206 で続きを返す。resume_pos の再計算をループ外へ巻き上げる等の回帰
    (=中断DLが毎回先頭からやり直しになる)をこのテストが検出する。
    """
    prefix_len = 4096  # 途中まで書き込ませるバイト数(chunk_size=1024 の倍数)
    seen_ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        seen_ranges.append(rng)
        if rng is None:
            # 初回: 先頭 prefix_len だけ流して途中で失敗させる(.part に部分データを残す)。
            async def _partial() -> AsyncIterator[bytes]:
                yield _FULL[:prefix_len]
                raise httpx.ReadError("mid-stream failure", request=request)

            return httpx.Response(200, content=_partial())
        # 再開: .part サイズ(prefix_len)を開始位置とする Range 要求へ 206 で続きを返す。
        start = int(rng.removeprefix("bytes=").split("-")[0])
        headers = {"Content-Range": f"bytes {start}-{len(_FULL) - 1}/{len(_FULL)}"}
        return httpx.Response(206, content=_FULL[start:], headers=headers)

    dest = tmp_path / "file.bin"
    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest, chunk_size=1024)

    assert dest.read_bytes() == _FULL
    assert not dest.with_name("file.bin.part").exists()
    # 1回目=Rangeなし、2回目=続き(bytes=<prefix>-)であること(先頭からのやり直しでない)。
    assert seen_ranges == [None, f"bytes={prefix_len}-"]


async def test_200_fallback_ignores_range_via_branch(tmp_path: Path) -> None:
    """range ヘッダを受けても 200 を返すサーバでは、先頭から書き直して完成する。

    Range 要求に 206 ではなく 200(=Range非対応)で全体を返すサーバを想定し、
    既存の不整合な .part が混ざらず、dest が正しい全体になることを確認する。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        # range の有無に関わらず常に 200 で全体を返す(Range 非対応サーバ)。
        assert request.headers.get("range") is not None, "既存 .part があれば Range が付くこと"
        return httpx.Response(200, content=_FULL)

    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(b"STALE-PARTIAL-DATA")  # 不整合な部分データ

    async with _client(handler) as client:
        await download_with_resume(client, _URL, dest)

    assert dest.read_bytes() == _FULL
    assert not dest.with_name("file.bin.part").exists()
