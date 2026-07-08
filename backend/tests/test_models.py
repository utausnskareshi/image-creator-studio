"""モデルカタログ・マネージャの単体テスト(ネットワーク非依存の範囲)。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ics_backend.config import Settings
from ics_backend.models.manager import ModelManager
from ics_backend.models.registry import get_entry, load_catalog

if TYPE_CHECKING:
    from ics_backend.models.types import ModelEntry


def test_catalog_loads_and_validates() -> None:
    """カタログが読み込め、IDが重複しないこと。"""
    catalog = load_catalog()
    assert len(catalog) > 0
    ids = [entry.id for entry in catalog]
    assert len(ids) == len(set(ids)), "モデルIDが重複しています"


def test_catalog_files_have_required_source_fields() -> None:
    """各ファイルがソース種別に応じた必須項目を持つこと。"""
    for entry in load_catalog():
        for file in entry.files:
            if file.source.value == "huggingface":
                assert file.repo, f"{entry.id}: huggingfaceには repo が必要"
            elif file.source.value == "url":
                assert file.url, f"{entry.id}: url には url が必要"


def test_get_entry() -> None:
    assert get_entry("sdxl-vae") is not None
    assert get_entry("__nonexistent__") is None


def test_is_installed_false_when_missing(tmp_path: Path) -> None:
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = get_entry("sdxl-vae")
    assert entry is not None
    assert mgr.is_installed(entry) is False


def test_uninstall_removes_files(tmp_path: Path) -> None:
    """ダミーファイルを配置→インストール済み判定→削除で消えること。"""
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = get_entry("sdxl-vae")
    assert entry is not None

    for file in entry.files:
        path = mgr.file_path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"dummy")

    assert mgr.is_installed(entry) is True
    mgr.uninstall(entry)
    assert mgr.is_installed(entry) is False


def test_multifile_install_detection(tmp_path: Path) -> None:
    """複数ファイル構成モデル(antelopev2の5 onnx)は全ファイル存在で判定される。"""
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = get_entry("insightface-antelopev2")
    assert entry is not None
    assert len(entry.files) == 5
    assert mgr.is_installed(entry) is False

    for file in entry.files:
        path = mgr.file_path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    assert mgr.is_installed(entry) is True
    mgr.uninstall(entry)
    assert mgr.is_installed(entry) is False


def test_extract_flag_install_detection(tmp_path: Path) -> None:
    """extractフラグ付きファイルは展開先ディレクトリの有無で判定される。"""
    from ics_backend.models.types import ModelEntry, ModelFile, ModelType, SourceKind

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = ModelEntry(
        id="pack",
        name="pack",
        type=ModelType.insightface,
        family="test",
        description="test",
        license="test",
        commercial_use=False,
        vram_min_mib=0,
        files=[
            ModelFile(
                source=SourceKind.url,
                dest_subdir="insightface/models",
                filename="pack.zip",
                url="http://example.com/pack.zip",
                extract=True,
            )
        ],
    )
    assert mgr.is_installed(entry) is False
    target = tmp_path / "models" / "insightface" / "models" / "pack"
    target.mkdir(parents=True, exist_ok=True)
    # 空の展開先は「途中で中断した不完全な展開」とみなし未導入扱いにする。
    assert mgr.is_installed(entry) is False
    # 実ファイルが1つでもあれば展開完了とみなしインストール済み。
    (target / "model.onnx").write_bytes(b"x")
    assert mgr.is_installed(entry) is True


def _make_controlnet_entry() -> ModelEntry:
    """dest_subdir にサブフォルダ(controlnet/instantid)を持つ通常ファイルのモデル定義を作る。

    アンインストール掃除テスト用。HuggingFace 由来の repo_path を模した実配置(ControlNetModel/ 等)を
    別途テスト側で用意し、掃除後に痕跡が残らないことを検証する。
    """
    from ics_backend.models.types import ModelEntry, ModelFile, ModelType, SourceKind

    return ModelEntry(
        id="instantid-controlnet",
        name="InstantID ControlNet",
        type=ModelType.controlnet,
        family="test",
        description="test",
        license="test",
        commercial_use=False,
        vram_min_mib=0,
        files=[
            ModelFile(
                source=SourceKind.huggingface,
                dest_subdir="controlnet/instantid",
                filename="diffusion_pytorch_model.safetensors",
                repo="test/instantid",
                repo_path="ControlNetModel/diffusion_pytorch_model.safetensors",
            )
        ],
    )


def test_uninstall_cleans_cache_and_empty_dirs(tmp_path: Path) -> None:
    """uninstall が実ファイル・HFキャッシュ・空サブフォルダ・空の中間ディレクトリを掃除すること。

    - dest_subdir 直下に実ファイルを配置してインストール済みにする。
    - dest_dir 直下に .cache/huggingface/ と repo_path 由来の空サブフォルダ ControlNetModel/ を作る。
    - uninstall 後、実ファイル削除・.cache 削除・空サブフォルダ削除に加え、空になった
      dest_subdir(controlnet/instantid) とその空の親(controlnet) が models_dir 直下まで削除されること。
    """
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _make_controlnet_entry()

    models_dir = tmp_path / "models"
    dest_dir = models_dir / "controlnet" / "instantid"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 実ファイル(インストール済みの本体)を配置する。
    real_file = mgr.file_path(entry.files[0])
    real_file.write_bytes(b"dummy")
    assert mgr.is_installed(entry) is True

    # HuggingFace ダウンロード時に残る .cache/huggingface/ を模して作る。
    hf_cache = dest_dir / ".cache" / "huggingface" / "download"
    hf_cache.mkdir(parents=True, exist_ok=True)
    (hf_cache / "meta.metadata").write_bytes(b"x")

    # repo_path(ControlNetModel/...) 由来の、finalize 後に取り残される空サブフォルダを作る。
    empty_sub = dest_dir / "ControlNetModel"
    empty_sub.mkdir(parents=True, exist_ok=True)

    mgr.uninstall(entry)

    # 実ファイルが消えていること(インストール判定も False)。
    assert not real_file.exists()
    assert mgr.is_installed(entry) is False
    # .cache と空サブフォルダが消えていること。
    assert not (dest_dir / ".cache").exists()
    assert not empty_sub.exists()
    # 空になった dest_subdir とその空の親が models_dir 直下まで削除されていること。
    assert not dest_dir.exists()
    assert not (models_dir / "controlnet").exists()
    # models_dir 自体は削除しない(models_root は掃除の停止点)。
    assert models_dir.exists()


def test_uninstall_keeps_shared_non_empty_dir(tmp_path: Path) -> None:
    """他モデルとサブフォルダ(controlnet)を共有する場合、非空の親ディレクトリは残ること。"""
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _make_controlnet_entry()

    models_dir = tmp_path / "models"
    dest_dir = models_dir / "controlnet" / "instantid"
    dest_dir.mkdir(parents=True, exist_ok=True)
    real_file = mgr.file_path(entry.files[0])
    real_file.write_bytes(b"dummy")

    # 別モデルが controlnet/ 直下を共有している状況を作る(このファイルは掃除対象外)。
    shared_dir = models_dir / "controlnet"
    other_file = shared_dir / "other-model.safetensors"
    other_file.write_bytes(b"other")

    mgr.uninstall(entry)

    # 対象モデルの dest_subdir(instantid) は空になり削除される。
    assert not dest_dir.exists()
    # 共有する controlnet/ は他モデルのファイルが残るため削除されない。
    assert shared_dir.exists()
    assert other_file.exists()


def test_uninstall_preserves_shared_cache_when_subdir_protected(tmp_path: Path) -> None:
    """保護対象 dest_subdir(進行中DLと共有)の .cache は残すこと。

    同じ dest_subdir を共有し得るため、削除対象の uninstall が進行中DLのレジュームメタ
    (.cache/huggingface の .incomplete 等)まで消すと、並行DLが先頭からやり直しになる。
    その dest_subdir を protected_subdirs に含めたとき .cache を温存する分岐を固定する。
    """
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _make_controlnet_entry()
    models_dir = tmp_path / "models"
    dest_dir = models_dir / "controlnet" / "instantid"
    dest_dir.mkdir(parents=True, exist_ok=True)
    real_file = mgr.file_path(entry.files[0])
    real_file.write_bytes(b"dummy")
    # 進行中DLのレジュームメタを模した共有 .cache を作る。
    hf_cache = dest_dir / ".cache" / "huggingface" / "download"
    hf_cache.mkdir(parents=True, exist_ok=True)
    (hf_cache / "meta.metadata").write_bytes(b"x")

    # この dest_subdir を保護対象に含める(進行中DLが共有している想定)。
    mgr.uninstall(entry, protected_subdirs=frozenset({"controlnet/instantid"}))

    # 本体は削除されるが、共有 .cache は温存される(並行DLのレジュームを壊さない)。
    assert not real_file.exists()
    assert (dest_dir / ".cache").exists()
    # .cache が残るため dest_dir は非空で残り、models_root への巻き上げ削除もされない。
    assert dest_dir.exists()


def test_uninstall_deletes_cache_when_only_unrelated_subdir_protected(tmp_path: Path) -> None:
    """保護対象が無関係な dest_subdir のみのときは、対象モデルの .cache を削除すること(残渣防止)。

    以前は「他DLが1つでもあれば」全 dest_subdir の .cache を残していたため、無関係な dest_subdir の
    .cache が不可視の残渣として残っていた。共有していない dest_subdir は必ず消すことを固定する。
    """
    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _make_controlnet_entry()  # dest_subdir = controlnet/instantid
    models_dir = tmp_path / "models"
    dest_dir = models_dir / "controlnet" / "instantid"
    dest_dir.mkdir(parents=True, exist_ok=True)
    real_file = mgr.file_path(entry.files[0])
    real_file.write_bytes(b"dummy")
    hf_cache = dest_dir / ".cache" / "huggingface" / "download"
    hf_cache.mkdir(parents=True, exist_ok=True)
    (hf_cache / "meta.metadata").write_bytes(b"x")

    # 進行中DLが占有するのは無関係な dest_subdir(checkpoints)のみ。
    mgr.uninstall(entry, protected_subdirs=frozenset({"checkpoints"}))

    # 共有していないため .cache は削除され、空の dest_dir も掃除される。
    assert not (dest_dir / ".cache").exists()
    assert not dest_dir.exists()


async def test_begin_uninstall_returns_downloading_subdirs(tmp_path: Path) -> None:
    """begin_uninstall は進行中の他モデルDLが占有する dest_subdir 集合を返すこと。

    以前の「他DLが1つでもあるか」の真偽値では、無関係な dest_subdir の .cache まで残して不可視の
    残渣にしていた。実際に共有する dest_subdir のみ保護するため、集合で返すことを固定する。
    """
    mgr = ModelManager(Settings(data_dir=tmp_path))
    other = get_entry("sdxl-vae")  # 実在カタログモデル(進行中DL役)
    assert other is not None
    other_subdirs = frozenset(f.dest_subdir for f in other.files)
    gate = asyncio.Event()

    async def _pending() -> None:
        await gate.wait()

    task = asyncio.create_task(_pending())
    mgr._tasks[other.id] = task
    try:
        # 別モデル(sdxl-vae)のDLが進行中 → その dest_subdir が保護対象として返る。
        assert mgr.begin_uninstall("some-other-target") == other_subdirs
        # sdxl-vae 自身のアンインストール時は自分を除外するため空集合。
        assert mgr.begin_uninstall(other.id) == frozenset()
    finally:
        gate.set()
        await task


def test_begin_uninstall_clears_progress_and_blocks_install(tmp_path: Path) -> None:
    """begin_uninstall が進捗を掃除し、以後 start_install が新規DLを起動しない(削除↔DL競合防止)。

    掃除しないと削除後も progress_of/active_downloads が古い completed/error を返し続け、画面復帰時の
    ポーリングが削除済みモデルで復活する。また削除中に start_install が走ると削除↔再生成の競合になる。
    掃除/拒否のどちらを戻しても本テストは失敗する。
    """
    from ics_backend.models.manager import DownloadProgress, DownloadState

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _make_controlnet_entry()
    # 完了済み進捗が残っている状態を作る。
    mgr._jobs[entry.id] = DownloadProgress(model_id=entry.id, state=DownloadState.completed)

    # begin_uninstall: 進捗を掃除し、以後の start_install を拒否するマークを立てる。他DL無しなので空集合。
    assert mgr.begin_uninstall(entry.id) == frozenset()
    assert mgr.progress_of(entry.id) is None

    # アンインストール処理中は start_install が新規 Task を作らず error 進捗を返す(実経路で検証)。
    prog = mgr.start_install(entry)
    assert prog.state is DownloadState.error
    assert mgr.is_downloading(entry.id) is False

    # 完了で解除すれば、以後は通常どおり install を許可する。
    mgr.end_uninstall(entry.id)
    assert entry.id not in mgr._uninstalling


def test_fits_vram_tolerates_nominal_vram_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """公称8GB(8192MiB)必要なモデルが、実8GBカードの報告値(8188)でも fits と判定される。

    GPUは公称より少なく total を報告するため、許容幅なしの厳密比較だと8GB向け旗艦モデル
    (Wan/FLUX/Z-Image=8192)が実8GBカードで誤って「VRAM不足」警告になっていた。
    """
    from types import SimpleNamespace

    from ics_backend.models import manager as manager_mod
    from ics_backend.models.types import ModelEntry, ModelType

    def _entry(vram_min_mib: int) -> ModelEntry:
        return ModelEntry(
            id="x",
            name="x",
            type=ModelType.checkpoint,
            family="test",
            description="test",
            license="test",
            commercial_use=False,
            vram_min_mib=vram_min_mib,
            files=[],
        )

    mgr = ModelManager(Settings(data_dir=tmp_path))
    # 実 RTX4060 Laptop の報告値(8188MiB)を模す。
    monkeypatch.setattr(manager_mod, "primary_gpu", lambda: SimpleNamespace(total_mib=8188))
    # 公称8GB(8192)は実8GB(8188)で fits(許容幅で救済)。
    assert mgr.fits_vram(_entry(8192)) is True
    # 明らかに大きい(12GB級)は依然として不足と判定する(誤って適合扱いにしない)。
    assert mgr.fits_vram(_entry(12000)) is False


def _single_file_url_entry(model_id: str) -> ModelEntry:
    """単一URLファイルの最小モデル定義(同時DL制限テスト用。_download_file はモックする)。"""
    from ics_backend.models.types import ModelEntry, ModelFile, ModelType, SourceKind

    return ModelEntry(
        id=model_id,
        name=model_id,
        type=ModelType.checkpoint,
        family="test",
        description="test",
        license="test",
        commercial_use=False,
        vram_min_mib=0,
        files=[
            ModelFile(
                source=SourceKind.url,
                dest_subdir="checkpoints",
                filename=f"{model_id}.safetensors",
                url="http://example.com/x",
            )
        ],
    )


async def test_downloads_are_bounded_by_concurrency_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同時ダウンロード数が _MAX_CONCURRENT_DOWNLOADS を超えないこと。

    上限+3 個のインストールを同時開始し、_download_file を止めて同時実行数の最大値を測る。
    無制限だと HF DL の to_thread がプールを枯渇させ /engine/start 等が遅延/タイムアウトするため、
    ここで上限が効いていることを固定する。
    """
    from ics_backend.models import manager as manager_mod

    mgr = ModelManager(Settings(data_dir=tmp_path))
    limit = manager_mod._MAX_CONCURRENT_DOWNLOADS
    active = 0
    peak = 0
    reached = asyncio.Event()
    gate = asyncio.Event()

    async def _fake_download_file(_file: object, _progress: object) -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active >= limit:
            reached.set()
        await gate.wait()
        active -= 1

    monkeypatch.setattr(mgr, "_download_file", _fake_download_file)

    for i in range(limit + 3):
        mgr.start_install(_single_file_url_entry(f"m{i}"))
    tasks = list(mgr._tasks.values())
    # limit 個が同時に走ったら通知される(それ以上は semaphore で待機)。
    await asyncio.wait_for(reached.wait(), timeout=2.0)
    # スケジューラを十分回しても、待機中タスクは semaphore を取れず active は増えない。
    for _ in range(20):
        await asyncio.sleep(0)
    assert peak == limit
    assert active == limit

    gate.set()  # 全DLを完了させ、タスクを片付ける。
    await asyncio.gather(*tasks, return_exceptions=True)


def _single_file_hf_entry(model_id: str, *, size_mb: int = 1) -> ModelEntry:
    """単一HuggingFaceファイルの最小モデル定義(HF DLの挙動テスト用。hf_hub_download はモックする)。"""
    from ics_backend.models.types import ModelEntry, ModelFile, ModelType, SourceKind

    return ModelEntry(
        id=model_id,
        name=model_id,
        type=ModelType.checkpoint,
        family="test",
        description="test",
        license="test",
        commercial_use=False,
        vram_min_mib=0,
        files=[
            ModelFile(
                source=SourceKind.huggingface,
                dest_subdir="checkpoints",
                filename=f"{model_id}.safetensors",
                repo="test/repo",
                size_mb=size_mb,
            )
        ],
    )


async def test_hf_download_retries_transient_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """一過性の接続断(WinError 10054 相当)で早期失敗せず、リトライ後に完了すること。

    テスト機で「すべてDL」時に多発した 10054 早期失敗への対策(アプリ側リトライ)を固定する。
    """
    import huggingface_hub

    from ics_backend.models import manager as manager_mod
    from ics_backend.models.manager import DownloadState

    # バックオフ待機を消してテストを高速化する。
    monkeypatch.setattr(manager_mod, "_RETRY_INITIAL_DELAY_SEC", 0.0)
    monkeypatch.setattr(manager_mod, "_RETRY_MAX_DELAY_SEC", 0.0)

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _single_file_hf_entry("m")
    target = mgr.file_path(entry.files[0])
    calls = {"n": 0}

    def _fake_hf(**kwargs: object) -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("[WinError 10054] 既存の接続はリモートホストに切断されました")
        # 3回目で成功: ダウンロード済みファイルを作って返す。
        dest = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x" * 16)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf)

    progress = mgr.start_install(entry)
    await asyncio.wait_for(mgr._tasks[entry.id], timeout=5.0)

    assert calls["n"] == 3  # 2回失敗→3回目成功
    assert progress.state is DownloadState.completed
    assert target.exists()


async def test_hf_download_gives_up_after_max_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """リトライを使い切っても失敗する場合は error 状態＋理由が記録されること(無言で消えない)。"""
    import huggingface_hub

    from ics_backend.models import manager as manager_mod
    from ics_backend.models.manager import DownloadState

    monkeypatch.setattr(manager_mod, "_RETRY_INITIAL_DELAY_SEC", 0.0)
    monkeypatch.setattr(manager_mod, "_RETRY_MAX_DELAY_SEC", 0.0)

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _single_file_hf_entry("m")
    calls = {"n": 0}

    def _fake_hf(**_kwargs: object) -> str:
        calls["n"] += 1
        raise ConnectionError("boom")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf)

    progress = mgr.start_install(entry)
    await asyncio.wait_for(mgr._tasks[entry.id], timeout=5.0)

    assert calls["n"] == manager_mod._MAX_DOWNLOAD_ATTEMPTS
    assert progress.state is DownloadState.error
    assert progress.error is not None and "boom" in progress.error


async def test_hf_download_stall_marks_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """実転送が進まない(ストール)場合、無進捗タイムアウトで error 化すること(幻の進捗で固着しない)。"""
    import threading

    import huggingface_hub

    from ics_backend.models import manager as manager_mod
    from ics_backend.models.manager import DownloadState

    # ストール閾値とポーリング間隔を極小化して高速に検知させる。
    monkeypatch.setattr(manager_mod, "_NO_PROGRESS_TIMEOUT_SEC", 0.3)
    monkeypatch.setattr(manager_mod, "_PROGRESS_POLL_INTERVAL_SEC", 0.05)

    release = threading.Event()

    def _fake_hf(**kwargs: object) -> str:
        # 進捗(.incomplete)を作らずブロックしてストールを模す。
        release.wait(timeout=5.0)
        dest = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf)

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _single_file_hf_entry("m")
    progress = mgr.start_install(entry)
    try:
        await asyncio.wait_for(mgr._tasks[entry.id], timeout=5.0)
        assert progress.state is DownloadState.error
        assert progress.error is not None and "進捗しません" in progress.error
    finally:
        release.set()  # 放置(orphan)スレッドを解放して後始末する。


def test_hf_downloaded_size_uses_own_incomplete_by_prefix(tmp_path: Path) -> None:
    """同一 .cache に複数の .incomplete が並んでも、HF命名の prefix で当該ファイルのみを測る。

    repo_path 無しの複数 checkpoint を同一 dest_subdir へ同時DLすると .incomplete が同じフォルダに
    並ぶ。最新mtime頼みだと他モデル分を流用しうるため、HF の <short_hash(<basename>.metadata)> で
    当該ファイルを一意特定できることを固定する(進捗計測とストール検知の取り違え防止)。
    """
    import base64
    import hashlib
    import os

    from ics_backend.models.manager import _hf_downloaded_size

    dest_dir = tmp_path / "checkpoints"
    cache = dest_dir / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    hf_path = "mine.safetensors"
    target = dest_dir / hf_path  # 未完成(存在しない)
    # このファイル固有の prefix = short_hash("mine.safetensors.metadata")。HF 1.x は毎回 uuid8 付きの
    # 新tmpを作りレジュームしないため、ハードキル由来の古い大残骸と、いま書き込み中の新tmpが同一 prefix で
    # 並びうる。prefix 一致の中でも「最新mtime」を選ぶ(=最大サイズに張り付かない)ことを固定する。
    prefix = base64.urlsafe_b64encode(hashlib.sha1(b"mine.safetensors.metadata").digest()).decode()
    old_residue = cache / f"{prefix}.etagOLD.uuidA.incomplete"
    active = cache / f"{prefix}.etagNEW.uuidB.incomplete"
    sibling = cache / "ZZZZOTHERHASH.etagX.incomplete"  # 別ファイルの残骸(prefix不一致)
    old_residue.write_bytes(b"x" * 5000)  # 同一ファイルの古い大残骸(ハードキル由来)
    active.write_bytes(b"y" * 100)  # いま書き込み中(小・新)
    sibling.write_bytes(b"z" * 9000)  # 別モデルの残骸(大)
    os.utime(old_residue, (1000, 1000))
    os.utime(active, (2000, 2000))

    # 兄弟(prefix不一致・9000)も古い大残骸(5000)も拾わず、prefix一致かつ最新mtimeの active(100)を返す。
    assert _hf_downloaded_size(dest_dir, hf_path, target) == 100


def test_newest_incomplete_size_prefers_recently_written(tmp_path: Path) -> None:
    """.incomplete 計測が「最大サイズ」ではなく「最新mtime(＝書き込み中)」を選ぶこと。

    同一フォルダの残骸(大きいが古い)を誤って拾い、他モデルのサイズを流用する事象への対策を固定する。
    """
    import os

    from ics_backend.models.manager import _newest_incomplete_size

    stale_large = tmp_path / "aaa.deadbeef.incomplete"
    fresh_small = tmp_path / "bbb.cafef00d.incomplete"
    stale_large.write_bytes(b"x" * 1000)  # 大きいが古い(残骸)
    fresh_small.write_bytes(b"y" * 10)  # 小さいが新しい(書き込み中)
    os.utime(stale_large, (1000, 1000))
    os.utime(fresh_small, (2000, 2000))

    # 最大(1000)ではなく最新(10)を返す。
    assert _newest_incomplete_size(tmp_path) == 10


def test_cleanup_stale_incomplete_removes_old_regardless_of_size(tmp_path: Path) -> None:
    """古い .incomplete 残骸を 0/非0 問わず掃除し、新しいもの(進行中DL)は温存すること。

    HF 1.x の local_dir DL はレジュームせず毎回 uuid8 付き新tmpを作るため、残る .incomplete は
    ハードキル由来の再利用されない残骸(0バイトとは限らず巨大にもなる)。年齢ゲートで進行中DL
    (書き込みで mtime 更新)は守りつつ、古い残骸はサイズに関わらず消す。
    """
    import os
    import time

    mgr = ModelManager(Settings(data_dir=tmp_path))
    entry = _single_file_hf_entry("m")  # dest_subdir="checkpoints"
    cache = mgr._settings.models_dir / "checkpoints" / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)

    stale_empty = cache / "stale.e1.incomplete"
    stale_nonzero = cache / "data.e2.incomplete"
    fresh = cache / "fresh.e3.incomplete"
    stale_empty.write_bytes(b"")
    stale_nonzero.write_bytes(b"x" * 128)
    fresh.write_bytes(b"y" * 256)
    now = time.time()
    os.utime(stale_empty, (now - 3600, now - 3600))  # 古い0バイト → 削除
    os.utime(stale_nonzero, (now - 3600, now - 3600))  # 古い非0残骸(HFはレジュームせず) → 削除
    os.utime(fresh, (now, now))  # 新しい(進行中DLの可能性) → 温存

    mgr._cleanup_stale_incomplete(entry)

    assert not stale_empty.exists()
    assert not stale_nonzero.exists()
    assert fresh.exists()
