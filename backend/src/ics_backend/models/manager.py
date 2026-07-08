"""モデルのダウンロード・インストール・アンインストール・状態管理。

ダウンロード元は HuggingFace(hf_hub_download) と 直接URL(httpx) に対応する。
zip等のアーカイブは安全に展開する(path traversal対策)。
すべての保存先は data_dir/models 配下に限定し、アンインストール時に完全削除できるようにする。
実際の大容量ダウンロードはユーザー実機で行う前提だが、ロジック自体はここに実装する。
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import logging
import shutil
import threading
import time
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import httpx

from ..config import Settings
from ..system.gpu import primary_gpu
from ..util.archive import safe_extractall
from ..util.download import download_with_resume
from .registry import get_entry
from .types import ModelEntry, ModelFile, SourceKind

logger = logging.getLogger(__name__)

_BYTES_PER_MIB = 1024 * 1024
_CHUNK_SIZE = 1024 * 1024  # 1MiB
# 同時ダウンロード数の上限。HuggingFace DL は hf_hub_download(同期)を to_thread で実行し、DL完了まで
# 共有スレッドプールのワーカーを占有し続ける。無制限だとプールが枯渇し、/engine/start 等の制御操作の
# to_thread がワーカーを得られず遅延/タイムアウトする。ディスク/帯域の過負荷も招くため小さめに制限する。
_MAX_CONCURRENT_DOWNLOADS = 3
# fits_vram の許容幅(MiB)。GPUは公称VRAM(8GB=8192MiB)より少なく total を報告する(予約/丸めで
# RTX4060 Laptop は 8188MiB 等)。厳密な <= 比較だと、8GB向けにキュレーションした8GB級モデル
# (vram_min_mib=8192)が実8GBカードで誤って「VRAM不足」警告になる。公称差を吸収するため許容する。
# 512MiB はGB階層(1024MiB刻み)を跨がないため、真に大きいモデルを誤って適合扱いにはしない。
_VRAM_FIT_TOLERANCE_MIB = 512

# HFダウンロードのリトライ回数(初回含む)。一過性の接続断(WinError 10054 等)を吸収する。
# 失敗した試行は例外送出でスレッドが終了済み＆HFが自身のtmpを unlink 済みのため、二重書き込みの
# 危険なく再取得できる(HF 1.x の local_dir DL はレジュームせず毎回0から取り直す点に注意)。
_MAX_DOWNLOAD_ATTEMPTS = 4
# リトライの待機(指数バックオフ)。初期2秒→倍々で最大15秒。
_RETRY_INITIAL_DELAY_SEC = 2.0
_RETRY_MAX_DELAY_SEC = 15.0
# このファイルの .incomplete サイズを監視して全体進捗へ反映する間隔(秒)。
_PROGRESS_POLL_INTERVAL_SEC = 0.7
# 無進捗ストール検知の閾値(秒)。この間、実転送(.incomplete の増分)が0のままならストールとみなし
# 失敗化する。Xet は独自タイムアウトを持たず外部からスレッドを中断できないため、自動リトライはせず
# (放置スレッドとの二重書き込みを避ける)、明確なエラーでユーザの再試行に委ねる。
# 誤検知を避けるため、通常のバースト転送やメタデータ取得より十分長い値にする。
_NO_PROGRESS_TIMEOUT_SEC = 180.0
# .incomplete 残骸を掃除する際の最小経過秒。これより新しいものは進行中DL(書き込みで mtime 更新)の
# 可能性があるため消さない(Windowsでは使用中ファイルはロックで削除不可だが、他OS/競合への保険)。
_STALE_INCOMPLETE_MIN_AGE_SEC = 60.0


class _DownloadStalledError(Exception):
    """ダウンロードが規定時間 進捗しなかった(ストール)ことを表す。

    自動リトライしない例外として扱う: to_thread 上の hf_hub_download はストールしても外部から
    中断できず放置(orphan)になるため、同一ファイルへ即座に再DLすると二重書き込みの恐れがある。
    ユーザに明確なエラーを見せ、再試行に委ねる(その頃には放置スレッドはTCP/接続断で終了している)。
    """


def _hf_incomplete_prefix(hf_path: str) -> str:
    """huggingface_hub(local_dir DL)がこのファイルに用いる .incomplete 名の先頭ハッシュを再現する。

    HF の incomplete 名は `<short_hash(<basename>.metadata)>.<etag>.incomplete`(_local_folder.py)で、
    short_hash = urlsafe_b64(sha1(name)) は etag に依存しないため、このファイル固有の先頭部分を
    算出できる。これで同一フォルダに並ぶ他モデル/残骸の .incomplete と区別して当該ファイルのみを
    測れる(repo_path 無しの複数 checkpoint を同一 dest_subdir へ同時DLしても取り違えない)。
    """
    basename = hf_path.rsplit("/", 1)[-1]
    meta_name = f"{basename}.metadata"
    return base64.urlsafe_b64encode(hashlib.sha1(meta_name.encode()).digest()).decode()


def _newest_incomplete_size(cache_dir: Path) -> int:
    """cache_dir 直下で最も新しく書き込まれた .incomplete のサイズを返す(無ければ0)。

    huggingface_hub 1.x の .incomplete は `<hash>.<etag>.incomplete` 命名で人間可読名を含まないため、
    ファイル名からの当該ファイル特定はできない。代わりに「実際に書き込み中＝mtimeが最新」の .incomplete を
    選ぶことで、同一フォルダに残る他ファイル/前回失敗分の残骸(サイズが大きいだけの無関係ファイル)を
    誤って拾わない。レジューム時も書き込み対象の mtime が更新されるため正しく追従できる。
    """
    newest_mtime = -1.0
    size = 0
    try:
        for path in cache_dir.glob("*.incomplete"):
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_mtime > newest_mtime:
                newest_mtime = st.st_mtime
                size = st.st_size
    except OSError:
        return 0
    return size


def _hf_downloaded_size(dest_dir: Path, hf_path: str, target: Path) -> int:
    """HFダウンロード中の当該ファイルの取得済みバイト数を推定する。

    finalize後は target、finalize前は dest_dir/hf_path、ダウンロード進行中は
    .cache/huggingface/download 配下で最も新しく書き込まれた .incomplete サイズを用いる。
    ディレクトリ全体ではなく当該サブディレクトリ内の最新 .incomplete に限定することで、同一フォルダへ
    同時DLする他モデルや前回失敗の残骸 .incomplete(サイズが大きいだけの無関係ファイル)が混入して
    進捗が過大計上/流用されるのを防ぐ(1.5B完了分を3Bの進捗として使い回す等の事象への対策)。
    """
    for candidate in (target, dest_dir / hf_path):
        try:
            if candidate.is_file():
                return candidate.stat().st_size
        except OSError:
            continue
    # HF は download/<hf_path の親ディレクトリ>/ に .incomplete を置く。当該ファイルの
    # サブディレクトリに限定して走査し、別サブフォルダのファイルの混入を避ける。
    cache = dest_dir / ".cache" / "huggingface" / "download"
    rel_dir = hf_path.rsplit("/", 1)[0] if "/" in hf_path else ""
    if rel_dir:
        cache = cache / rel_dir
    # まず HF 命名から算出した当該ファイル固有の prefix で .incomplete を特定する。これにより
    # 同一 rel_dir に複数の .incomplete(repo_path 無しの別 checkpoint 同時DL等)が並んでも、
    # 進捗計測とストール検知が正しく「このファイル」だけを測る。prefix は urlsafe_b64 で
    # glob 特殊文字を含まないためそのまま glob 可能。
    prefix = _hf_incomplete_prefix(hf_path)
    try:
        matches = list(cache.glob(f"{prefix}.*.incomplete"))
    except OSError:
        matches = []
    if matches:
        # prefix 一致が複数並ぶ場合(ハードキルで残った同一ファイルの非0残骸＋今のtmp 等。HF 1.x は
        # local_dir DL で毎回 <prefix>.<etag>.<uuid8>.incomplete を新規作成しレジュームしないため併存
        # しうる)は、最大サイズではなく「最も新しく書き込まれた(mtime最大)」ものを選ぶ。max(size) だと
        # 大きい残骸に張り付き、raw current 基準のストール検知が実転送中でも誤発火する。
        newest_mtime = -1.0
        size = 0
        found = False
        for path in matches:
            try:
                st = path.stat()
            except OSError:
                continue
            found = True
            if st.st_mtime > newest_mtime:
                newest_mtime = st.st_mtime
                size = st.st_size
        if found:
            return size
    # prefix で特定できない(HF命名変更/未生成)場合のみ、最新mtimeの .incomplete へフォールバック
    # する(従来動作。単独DLでは正しく、同時DLでは近似)。
    return _newest_incomplete_size(cache)


class DownloadState(StrEnum):
    """ダウンロードジョブの状態。"""

    pending = "pending"
    downloading = "downloading"
    completed = "completed"
    error = "error"


@dataclass
class DownloadProgress:
    """1モデルのダウンロード進捗。"""

    model_id: str
    state: DownloadState = DownloadState.pending
    downloaded_bytes: int = 0
    total_bytes: int = 0
    current_file: str = ""
    error: str | None = None


ProgressCallback = Callable[[DownloadProgress], None]


class ModelManager:
    """モデルのDL/配置/削除/状態を管理する。

    ダウンロードジョブは asyncio.Task として非同期に実行し、進捗を保持する。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._jobs: dict[str, DownloadProgress] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        # アンインストール処理中のモデルID(この間 start_install は新規DL起動を拒否する)。
        self._uninstalling: set[str] = set()
        # 同時ダウンロード数を制限し、スレッドプール枯渇(制御操作の遅延)とディスク/帯域の過負荷を防ぐ。
        self._download_sem = asyncio.Semaphore(_MAX_CONCURRENT_DOWNLOADS)
        # 主GPUの総VRAM(MiB)のプロセス内キャッシュ。総VRAMは実行中不変のため一度だけ取得する。
        # list_models はカタログ全件で fits_vram を呼ぶため、毎回 NVML を初期化/終了すると高負荷になり、
        # 並行呼び出し時に NVML が競合する恐れもある。ロックで直列化し1回に抑える。
        self._gpu_lock = threading.Lock()
        self._gpu_total_mib: int | None = None
        self._gpu_queried = False

    # ===== パス・状態 =====
    def file_path(self, file: ModelFile) -> Path:
        """ファイルの保存先絶対パス(data_dir/models/<dest_subdir>/<filename>)。"""
        return self._settings.models_dir / file.dest_subdir / file.filename

    def _extract_target_dir(self, file: ModelFile) -> Path:
        """展開型ファイルの展開先ディレクトリ(アーカイブのstem名)。"""
        stem = Path(file.filename).stem
        return self._settings.models_dir / file.dest_subdir / stem

    def is_installed(self, entry: ModelEntry) -> bool:
        """全構成ファイル(展開型は展開先ディレクトリ)が存在すればインストール済みとみなす。"""
        for file in entry.files:
            if file.extract:
                target = self._extract_target_dir(file)
                # 存在かつ非空(途中中断による空/不完全な展開は未導入とみなし再取得させる)。
                # 読み取り不可(ACL/I-O)時は exists 相当へフォールバックし、例外を呼び出し元へ波及させない。
                try:
                    ready = target.is_dir() and any(target.iterdir())
                except OSError:
                    ready = target.exists()
                if not ready:
                    return False
            elif not self.file_path(file).exists():
                return False
        return True

    def declared_size_mb(self, entry: ModelEntry) -> int:
        """カタログ宣言上の合計サイズ(MB)。"""
        return sum(f.size_mb for f in entry.files)

    def disk_size_bytes(self, entry: ModelEntry) -> int:
        """実ディスク上の合計サイズ(バイト)。未配置ファイルは0。

        アンインストール(rmtree/unlink)やDL(move)と並行して呼ばれると、列挙後にファイルが消える
        (TOCTOU)ことがある。個々の stat 失敗は 0 とみなしスキップして集計を継続する
        (is_installed / _hf_downloaded_size と同じ防御。/models/disk/usage が 500 になるのを防ぐ)。
        """
        total = 0
        for file in entry.files:
            if file.extract:
                target = self._extract_target_dir(file)
                with contextlib.suppress(OSError):
                    if target.is_dir():
                        for p in target.rglob("*"):
                            with contextlib.suppress(OSError):
                                if p.is_file():
                                    total += p.stat().st_size
            else:
                path = self.file_path(file)
                with contextlib.suppress(OSError):
                    if path.is_file():
                        total += path.stat().st_size
        return total

    def _primary_gpu_total_mib(self) -> int | None:
        """主GPUの総VRAM(MiB)を一度だけ取得してキャッシュする(GPU無し/取得不能は None)。

        総VRAMは実行中不変のため再取得しない。ロックで NVML 呼び出しを直列化し、list_models の
        全件走査や並行呼び出しでも1回で済ませる(取得不能時は None をキャッシュ=以後は許容側に倒す)。
        """
        if not self._gpu_queried:
            with self._gpu_lock:
                # ロック待ちの間に他スレッドが確定済みなら再問い合わせしない。
                if not self._gpu_queried:
                    gpu = primary_gpu()
                    self._gpu_total_mib = gpu.total_mib if gpu is not None else None
                    self._gpu_queried = True
        return self._gpu_total_mib

    def fits_vram(self, entry: ModelEntry) -> bool:
        """実機の総VRAMで動作見込みがあるか。GPU情報不明時は判定不能として許容する。

        GPUは公称VRAMより少なく total を報告する(8GB→8188MiB 等)ため、公称差
        (_VRAM_FIT_TOLERANCE_MIB)を許容し、8GB向けにキュレーションした8GB級モデル
        (vram_min_mib=8192)が実8GBカードで誤って不足警告にならないようにする。
        """
        total_mib = self._primary_gpu_total_mib()
        if total_mib is None:
            return True
        return entry.vram_min_mib <= total_mib + _VRAM_FIT_TOLERANCE_MIB

    # ===== ジョブ管理 =====
    def progress_of(self, model_id: str) -> DownloadProgress | None:
        """指定モデルのダウンロード進捗を返す(無ければ None)。"""
        return self._jobs.get(model_id)

    def active_jobs(self) -> list[DownloadProgress]:
        """完了以外(待機/DL中/失敗)のダウンロード進捗を返す(画面復帰時の状態復元用)。"""
        return [p for p in self._jobs.values() if p.state is not DownloadState.completed]

    def is_downloading(self, model_id: str) -> bool:
        """指定モデルのダウンロードが進行中(Task 未完了)か。uninstall の競合防止に使う。"""
        task = self._tasks.get(model_id)
        return task is not None and not task.done()

    def start_install(self, entry: ModelEntry) -> DownloadProgress:
        """ダウンロードを非同期で開始する。実行中なら既存の進捗を返す。"""
        if entry.id in self._uninstalling:
            # アンインストール処理中の同一モデルは新規DLを起動しない(削除↔DLの競合・オーファン防止)。
            progress = DownloadProgress(
                model_id=entry.id,
                state=DownloadState.error,
                error="アンインストール処理中です。完了後に再度お試しください。",
            )
            self._jobs[entry.id] = progress
            return progress
        running = self._tasks.get(entry.id)
        if running is not None and not running.done():
            return self._jobs[entry.id]

        progress = DownloadProgress(
            model_id=entry.id,
            total_bytes=self.declared_size_mb(entry) * _BYTES_PER_MIB,
        )
        self._jobs[entry.id] = progress
        self._tasks[entry.id] = asyncio.create_task(self._run_install(entry, progress))
        return progress

    async def _run_install(self, entry: ModelEntry, progress: DownloadProgress) -> None:
        try:
            # 同時DL数を上限までに絞る。取得待ちの間は pending(待機)のまま表示され、枠が空くと開始する。
            async with self._download_sem:
                progress.state = DownloadState.downloading
                for file in entry.files:
                    progress.current_file = file.filename
                    await self._download_file(file, progress)
                progress.state = DownloadState.completed
        except Exception as exc:  # DL失敗は状態に記録(握りつぶさない)
            progress.state = DownloadState.error
            progress.error = str(exc)
            logger.exception("モデルのダウンロードに失敗しました: %s", entry.id)
        finally:
            # 完了/失敗後はタスク参照を片付け、再実行を可能にする(進捗は参照用に残す)。
            self._tasks.pop(entry.id, None)
            # ハードキル由来の古い .incomplete 残骸を掃除する(HF 1.x は local_dir DL でレジュームせず
            # プロセス固有tmpを使うため、残骸は再利用されず溜まる)。掃除失敗はDL結果に影響させない。
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._cleanup_stale_incomplete, entry)

    # ===== ダウンロード実体 =====
    async def _download_file(self, file: ModelFile, progress: DownloadProgress) -> None:
        dest_dir = self._settings.models_dir / file.dest_subdir
        dest_dir.mkdir(parents=True, exist_ok=True)

        if file.source is SourceKind.huggingface:
            await self._download_huggingface(file, dest_dir, progress)
        elif file.source is SourceKind.url:
            await self._download_url(file, dest_dir, progress)
        else:  # pragma: no cover - Enum網羅
            raise ValueError(f"未対応のダウンロード元です: {file.source}")

        if file.sha256:
            # ハッシュ検証はファイル全体を読むブロッキング処理のため別スレッドへ退避し、
            # イベントループ(進捗ポーリング/エンジン制御等)を塞がない(_extract_archive と同様)。
            await asyncio.to_thread(self._verify_sha256, self.file_path(file), file.sha256)

        if file.extract:
            await asyncio.to_thread(self._extract_archive, file, dest_dir)

    def _extract_archive(self, file: ModelFile, dest_dir: Path) -> None:
        """ダウンロードしたアーカイブを安全に展開し、元アーカイブを削除する。"""
        archive_path = dest_dir / file.filename
        with zipfile.ZipFile(archive_path) as archive:
            safe_extractall(archive, dest_dir)
        archive_path.unlink(missing_ok=True)

    async def _download_huggingface(
        self, file: ModelFile, dest_dir: Path, progress: DownloadProgress
    ) -> None:
        repo = file.repo
        if repo is None:
            raise ValueError(f"huggingfaceソースには repo が必要です: {file.filename}")
        from huggingface_hub import hf_hub_download

        # HFリポジトリ内のパス(サブフォルダ含む)。未指定なら保存名と同じ。
        hf_path = file.repo_path or file.filename

        # 高速化はライブラリ標準の挙動に委ねる(追加実装は持たない):
        #  - hf_xet 同梱時(huggingface-hub[hf_xet])は、Xet対応リポジトリで chunk ベースの
        #    高速DL・重複排除が自動的に使われる。
        #  - huggingface_hub 1.x の local_dir DL は毎回プロセス固有tmp(<hash>.<etag>.<uuid8>.incomplete)
        #    へ取得し、失敗時は自身で unlink・レジュームしない(=途中から再開せず0から取り直す)。app層
        #    リトライ(_run_with_retry)も再取得になるが、失敗試行のtmpはHFが削除済みで二重書き込みは起きない。
        # hf_hub_download は同期APIのため別スレッドで実行し、イベントループを塞がない。
        def _run() -> str:
            return hf_hub_download(
                repo_id=repo,
                filename=hf_path,
                local_dir=str(dest_dir),
                revision=file.revision,
            )

        target = self.file_path(file)

        def _finalize(downloaded: str) -> None:
            # repo_path にサブフォルダが含まれる場合、保存名(basename)へ正規化して移動する。
            # 解決/移動はブロッキングI/Oのため別スレッドで行いイベントループを塞がない。
            downloaded_path = Path(downloaded)
            if downloaded_path.resolve() != target.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(downloaded_path), str(target))

        # HFは粗い進捗(ファイル単位)しか返さないため、ダウンロード中に当該ファイルのサイズを
        # 監視して全体進捗へ反映する(hf_xet等の高速DLは維持する)。ディレクトリ全体ではなく
        # 当該ファイルのみを測り、同一フォルダへの同時DLや完了済みファイルの混入を防ぐ。
        expected = file.size_mb * _BYTES_PER_MIB
        base = progress.downloaded_bytes

        async def _attempt() -> None:
            """1回のDL試行。watcherで進捗反映＋無進捗ストール検知を行う。"""
            stop = asyncio.Event()
            stalled = asyncio.Event()

            async def _watch() -> None:
                loop = asyncio.get_running_loop()
                # ストール検知は「実ファイルの生の取得済みバイト(current)」で行う。表示用の measured は
                # 宣言サイズ(expected)で頭打ちにクランプするため、実サイズが宣言超過のファイルでは
                # measured が expected で止まり、実転送が続いていても誤ってストール判定してしまう。
                # 生の current なら宣言超過分の転送も増分として捉えられ、誤検知しない。
                last_current = -1
                last_at = loop.time()
                while not stop.is_set():
                    current = await asyncio.to_thread(
                        _hf_downloaded_size, dest_dir, hf_path, target
                    )
                    # 表示用: 単調増加を保ちつつ、このファイルの宣言サイズを上限にクランプする。
                    measured = base + min(current, expected)
                    if measured > progress.downloaded_bytes:
                        progress.downloaded_bytes = measured
                    # 無進捗ストール検知: 生の current が増えた時刻を記録し、閾値を超えて増分0なら
                    # ストールとみなす(Xet も .incomplete へ書き込むため、増分0=実転送停止)。
                    now = loop.time()
                    if current > last_current:
                        last_current = current
                        last_at = now
                    elif now - last_at >= _NO_PROGRESS_TIMEOUT_SEC:
                        stalled.set()
                        return
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=_PROGRESS_POLL_INTERVAL_SEC)

            watcher = asyncio.create_task(_watch())
            run_task = asyncio.create_task(asyncio.to_thread(_run))
            stalled_task = asyncio.create_task(stalled.wait())
            try:
                await asyncio.wait({run_task, stalled_task}, return_when=asyncio.FIRST_COMPLETED)
                if run_task.done():
                    # DL例外はここで再送出され、_run_with_retry がリトライ可否を判定する。
                    downloaded = run_task.result()
                    await asyncio.to_thread(_finalize, downloaded)
                else:
                    # ストール検知。to_thread の hf_hub_download は外部から中断できないため run_task は
                    # 放置する(接続断/TCPタイムアウトで最終的に終了)。例外が「未回収」警告にならないよう
                    # done コールバックで回収し、ストールは自動リトライしない例外として送出する。
                    run_task.add_done_callback(lambda t: t.exception())
                    raise _DownloadStalledError(
                        f"{int(_NO_PROGRESS_TIMEOUT_SEC)}秒間ダウンロードが進捗しませんでした。"
                        "ネットワークを確認し、再度ダウンロードしてください。"
                    )
            finally:
                stop.set()
                stalled_task.cancel()
                # watcher/stalled の例外・キャンセルが本来のDL例外を覆い隠さないよう抑制して回収する。
                with contextlib.suppress(Exception):
                    await watcher
                with contextlib.suppress(asyncio.CancelledError):
                    await stalled_task

        await self._run_with_retry(_attempt, label=file.filename)
        # 完了時はこのファイルの宣言サイズ分を確定させる。
        progress.downloaded_bytes = base + expected

    async def _run_with_retry(self, attempt: Callable[[], Awaitable[None]], *, label: str) -> None:
        """DL試行 attempt を、一過性エラー時に指数バックオフでリトライする。

        - _DownloadStalledError は自動リトライしない: 放置された hf_hub_download スレッドと同一ファイルへ
          即座に再DLすると二重書き込みの恐れがあるため、ユーザの再試行に委ねる。
        - それ以外のネットワーク系例外(WinError 10054 等)は再試行する。失敗した試行は例外送出でスレッドが
          終了済みであり、.cache からレジュームしつつ二重書き込みの危険なく再開できる。
        """
        delay = _RETRY_INITIAL_DELAY_SEC
        last_exc: Exception | None = None
        for attempt_no in range(1, _MAX_DOWNLOAD_ATTEMPTS + 1):
            try:
                await attempt()
                return
            except _DownloadStalledError:
                raise  # ストールは即失敗させる(自動リトライしない)
            except Exception as exc:  # DLの一過性エラー(接続断等)を広く吸収して再試行する
                last_exc = exc
                if attempt_no >= _MAX_DOWNLOAD_ATTEMPTS:
                    break
                logger.warning(
                    "ダウンロード試行 %d/%d 失敗(%s): %s — %.0f秒後に再試行します",
                    attempt_no,
                    _MAX_DOWNLOAD_ATTEMPTS,
                    label,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, _RETRY_MAX_DELAY_SEC)
        # ここに到達するのはリトライを使い切った場合のみ。最後の例外を送出して失敗を伝える。
        assert last_exc is not None
        raise last_exc

    async def _download_url(
        self, file: ModelFile, dest_dir: Path, progress: DownloadProgress
    ) -> None:
        if file.url is None:
            raise ValueError(f"urlソースには url が必要です: {file.filename}")
        dest = dest_dir / file.filename
        # このファイル開始前の累積バイト数。再開・進捗はここを基準に積み上げる。
        base = progress.downloaded_bytes

        def on_progress(written: int) -> None:
            # 現ファイルの保存済みバイト(レジューム分を含む)を全体進捗へ反映する。
            # 200リスタートで written が 0 に戻っても全体進捗を後退させない(単調性を保証)。
            progress.downloaded_bytes = max(progress.downloaded_bytes, base + written)

        # 接続/読み取りに上限を設け、ストール時はリトライ(続きから再開)で回復させる。
        timeout = httpx.Timeout(30.0, read=60.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            await download_with_resume(client, file.url, dest, progress_cb=on_progress)

    def _verify_sha256(self, path: Path, expected: str) -> None:
        digest = hashlib.sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != expected.lower():
            raise ValueError(f"ハッシュ不一致: {path.name} (expected={expected}, got={actual})")

    def _cleanup_stale_incomplete(self, entry: ModelEntry) -> None:
        """entry の各 dest_subdir 配下の HF DLキャッシュから、古い .incomplete 残骸を削除する。

        huggingface_hub 1.x の local_dir DL はダウンロード先を毎回 <hash>.<etag>.<uuid8>.incomplete という
        プロセス固有tmpにし、失敗時は自身で unlink・再試行/レジュームでは再利用しない(新uuidで0から取得)。
        よって .incomplete が残るのはプロセスのハードキル(クラッシュ/電源断で finally 未実行)由来で、二度と
        使われないまま data_dir 内に不可視の残骸(0バイトとは限らず巨大にもなる)として溜まる。進行中DLの
        tmp は書き込みで mtime が更新され続けるため、更新から一定時間(_STALE_INCOMPLETE_MIN_AGE_SEC)経過
        したものだけを削除して活動中のDLを消さない(Windowsでは使用中ファイルはロックで削除不可なので、
        この年齢ゲートは他OS/競合への保険)。残骸を残さないことは進捗計測(prefix一致の取り違え)の暴発
        防止にもなる。ブロッキングI/Oのため to_thread から呼ぶ前提。
        """
        now = time.time()
        seen: set[Path] = set()
        for file in entry.files:
            cache = (
                self._settings.models_dir / file.dest_subdir / ".cache" / "huggingface" / "download"
            )
            if cache in seen or not cache.exists():
                continue
            seen.add(cache)
            for path in cache.rglob("*.incomplete"):
                with contextlib.suppress(OSError):
                    if now - path.stat().st_mtime >= _STALE_INCOMPLETE_MIN_AGE_SEC:
                        path.unlink()

    # ===== アンインストール =====
    def begin_uninstall(self, model_id: str) -> frozenset[str]:
        """(イベントループで呼ぶ)アンインストール開始を記録し、進捗/タスク参照を掃除する。

        以後 start_install は当該モデルの新規DL起動を拒否するため、削除↔DL の競合や走行タスクの
        オーファン化を防げる。進捗/タスクの掃除もここ(イベントループ上・await 無し=原子的)で行い、
        スレッド側 uninstall の末尾で並行 start_install の新規参照を消してしまう問題を避ける。
        戻り値は「進行中の他モデルDLが占有する dest_subdir の集合」で、uninstall がその dest_subdir の
        .cache のみ残す(=実際に共有している場合だけ保護する)判断に使う。以前は「他DLが1つでもあるか」の
        真偽値で、無関係な dest_subdir の .cache まで残して不可視の残渣にしていた。_tasks の走査も
        イベントループ上で行うため、スレッド側からの走査による dict 変更競合(RuntimeError)を避けられる。
        """
        protected: set[str] = set()
        for mid, task in self._tasks.items():
            if mid == model_id or task.done():
                continue
            other = get_entry(mid)
            if other is not None:
                protected.update(f.dest_subdir for f in other.files)
        self._uninstalling.add(model_id)
        self._jobs.pop(model_id, None)
        self._tasks.pop(model_id, None)
        return frozenset(protected)

    def end_uninstall(self, model_id: str) -> None:
        """(イベントループで呼ぶ)アンインストール完了を記録し、install を再び許可する。"""
        self._uninstalling.discard(model_id)

    def uninstall(
        self, entry: ModelEntry, *, protected_subdirs: frozenset[str] = frozenset()
    ) -> None:
        """モデルの全構成ファイルを削除し、空になった中間ディレクトリと HF キャッシュ残骸も掃除する。

        ブロッキングI/Oのため to_thread で実行する前提。進捗/タスクの掃除と install との競合防止は
        begin_uninstall/end_uninstall(イベントループ側)が担い、本メソッドは純粋な削除のみを行う。
        protected_subdirs(進行中の他モデルDLが占有する dest_subdir 集合)に含まれる dest_subdir の
        .cache(HF の .incomplete 等)のみ残す(実際に共有している場合だけ保護し、無関係な .cache は消す)。
        """
        touched: dict[Path, str] = {}
        for file in entry.files:
            dest_dir = self._settings.models_dir / file.dest_subdir
            touched[dest_dir] = file.dest_subdir
            # DL中断で残る .part(url DLはレジューム用に <dest>.part を保持する)を必ず掃除する。
            # 消さないとディスクを占有し続け、disk/usage にも計上されず不可視のまま残る。
            (dest_dir / f"{file.filename}.part").unlink(missing_ok=True)
            if file.extract:
                target = self._extract_target_dir(file)
                if target.exists():
                    # 削除失敗(実行中ファイルの PermissionError 等)は握りつぶさず伝播させ、API層で
                    # 500(ファイル使用中の可能性)として返す(単一ファイル unlink と挙動を揃える)。
                    shutil.rmtree(target)
                # 展開失敗(BadZipFile 等)で残ったアーカイブ本体も削除する。
                (dest_dir / file.filename).unlink(missing_ok=True)
            else:
                path = self.file_path(file)
                if path.exists():
                    path.unlink()
        for dest_dir, subdir in touched.items():
            self._cleanup_empty(dest_dir, skip_cache=subdir in protected_subdirs)

    def _cleanup_empty(self, dest_dir: Path, *, skip_cache: bool = False) -> None:
        """dest_dir の HF キャッシュと空サブフォルダを掃除し、空になった dest_dir と空の親を
        models_dir まで遡って削除する(rmdir は空のときのみ成功するため他モデルと共有する分は残る)。

        skip_cache=True のときは共有 dest_subdir の .cache を消さない(他モデルの進行中DLを壊さない)。
        """
        models_root = self._settings.models_dir
        # 掃除対象は必ず models_dir の真下の階層に限定する(dest_subdir が ""/"." 等でも
        # models_dir 直下の .cache や他モデルを巻き込まないための防御)。
        if dest_dir == models_root or models_root not in dest_dir.parents:
            return
        cache = dest_dir / ".cache"
        if not skip_cache and cache.exists():
            shutil.rmtree(cache, ignore_errors=True)
        if dest_dir.is_dir():
            # repo_path 由来の空サブフォルダ(ControlNetModel/・split_files/ 等)を深い順に削除する。
            for sub in sorted((p for p in dest_dir.rglob("*") if p.is_dir()), reverse=True):
                with contextlib.suppress(OSError):
                    sub.rmdir()  # 空でなければ失敗して残る(安全)
        # 空になった dest_dir と空の親を models_dir 直下まで遡って削除する。
        current = dest_dir
        while current != models_root and models_root in current.parents:
            try:
                current.rmdir()
            except OSError:
                break  # 空でない(他モデルと共有)ため以降は残す
            current = current.parent
