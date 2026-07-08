"""ComfyUIエンジンのセットアップ(ブートストラップ)。

クリーンなWindowsを前提に、アプリ導入後に data_dir/runtime 配下へ ComfyUI 実行環境を構築する。
uv のキャッシュ・Python本体も含め、構築物はすべて data_dir 配下に閉じ込めるため、
アンインストール(data_dir削除)で痕跡なく消去できる。
実際の構築(大容量DL/ビルド)はユーザー実機で実行する想定で、本モジュールは手順・進捗・
各コマンドの組み立てを提供する。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import httpx

from .config import Settings
from .env_isolation import hf_cache_env
from .system.gpu import primary_gpu
from .util.archive import safe_extractall
from .util.download import download_with_resume

logger = logging.getLogger(__name__)

# 固定バージョン(再現性確保のため。実際の最新タグは導入時に確認・更新する)
UV_VERSION = "0.11.16"
COMFYUI_REF = "master"  # 暫定。安定運用時は固定タグへ切り替える
# RTX(CUDA)向け PyTorch のインデックス。
# ComfyUI の DynamicVRAM(既定の省メモリ機構)は PyTorch 2.8+ が必須。
# PyTorch の CUDA ビルド選択。cu128(CUDA 12.8)は Blackwell(sm_120, RTX 50系)を含む sm_75〜sm_120 を
# サポートし、既存の Ada(sm_89, 例: RTX 4060)も引き続き動作する。cu126 は sm_90(Hopper)までで、RTX 50系
# (sm_120)では画像生成時に CLIP/UNet のカーネル起動が "no kernel image is available"(cudaErrorNoKernelImage
# ForDevice)で失敗するため cu128 を使う(実機 RTX 5090 で確認)。CUDA ランタイムは wheel が同梱するため、
# ドライバが CUDA 12.8 対応(近年のドライバは満たす)であればよい。
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"

_UV_ZIP_URL = (
    f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/"
    "uv-x86_64-pc-windows-msvc.zip"
)
_COMFYUI_ZIP_URL = (
    f"https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/{COMFYUI_REF}.zip"
)

# 取得するカスタムノード(git非依存・zip展開)。クリーン環境へ機能を追加するために導入する。
# (name, zip_url) の組。デフォルトブランチ名はリポジトリにより異なるため導入時に確認・更新する。
CUSTOM_NODES: tuple[tuple[str, str], ...] = (
    # ポーズ抽出(DWPreprocessor 等)
    (
        "comfyui_controlnet_aux",
        "https://github.com/Fannovel16/comfyui_controlnet_aux/archive/refs/heads/main.zip",
    ),
    # 顔固定(InstantIDModelLoader / InstantIDFaceAnalysis / ApplyInstantID)
    (
        "ComfyUI_InstantID",
        "https://github.com/cubiq/ComfyUI_InstantID/archive/refs/heads/main.zip",
    ),
    # 背景除去("Image Remove Background (rembg)")
    (
        "rembg-comfyui-node",
        "https://github.com/Jcd1230/rembg-comfyui-node/archive/refs/heads/master.zip",
    ),
    # パラパラ動画(AnimateDiff/AnimateLCM。motion module による一貫した連続フレーム生成)
    (
        "ComfyUI-AnimateDiff-Evolved",
        "https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved/archive/refs/heads/main.zip",
    ),
)

# 顔固定/背景除去に必要なPython依存(各ノードのrequirementsに含まれない/確実に導入したいもの)。
# NVIDIA(CUDA)前提のため onnxruntime ではなく onnxruntime-gpu を使う。
# rembgノードはroot直下にrequirements.txtを持たないため、ここでの指定が唯一の導入経路。
# GPU実行のため [gpu] エクストラ(onnxruntime-gpuを引き込む)を指定する。
_EXTRA_PIP_PACKAGES: tuple[str, ...] = (
    "insightface",
    "onnxruntime-gpu",
    "rembg[gpu]",
)


class SetupStep(StrEnum):
    """セットアップの各手順。"""

    ensure_uv = "ensure_uv"
    fetch_comfyui = "fetch_comfyui"
    fetch_custom_nodes = "fetch_custom_nodes"
    create_venv = "create_venv"
    install_torch = "install_torch"
    install_requirements = "install_requirements"
    configure_paths = "configure_paths"


SETUP_STEPS: tuple[SetupStep, ...] = (
    SetupStep.ensure_uv,
    SetupStep.fetch_comfyui,
    SetupStep.fetch_custom_nodes,
    SetupStep.create_venv,
    SetupStep.install_torch,
    SetupStep.install_requirements,
    SetupStep.configure_paths,
)


class SetupRunState(StrEnum):
    """セットアップ全体の状態。"""

    idle = "idle"
    running = "running"
    completed = "completed"
    error = "error"


@dataclass
class SetupProgress:
    """セットアップの進捗。"""

    state: SetupRunState = SetupRunState.idle
    current_step: SetupStep | None = None
    completed_steps: list[SetupStep] = field(default_factory=list)
    error: str | None = None


def build_extra_model_paths_yaml(models_dir: Path) -> str:
    """ComfyUIに data_dir/models を参照させる extra_model_paths.yaml の内容を生成する(純粋関数)。"""
    base = str(models_dir).replace("\\", "/")
    lines = [
        "image_creator_studio:",
        f"  base_path: {base}",
        "  checkpoints: checkpoints",
        "  diffusion_models: diffusion_models",
        "  loras: loras",
        "  vae: vae",
        "  text_encoders: text_encoders",
        "  clip_vision: clip_vision",
        "  controlnet: controlnet",
        "  upscale_models: upscale_models",
        "  ipadapter: ipadapter",
        "  instantid: instantid",
        "  insightface: insightface",
        "  animatediff_models: animatediff_models",
    ]
    return "\n".join(lines) + "\n"


class EngineBootstrapper:
    """ComfyUI実行環境のセットアップを進捗付きで実行する。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._progress = SetupProgress()
        self._task: asyncio.Task[None] | None = None

    def is_ready(self) -> bool:
        """ComfyUI本体・専用Python環境・最終セットアップ生成物が揃って初めて「構築済み」とみなす。

        extra_model_paths.yaml は SETUP_STEPS の最終段(configure_paths)で書き出される。これを条件に
        含めることで、依存インストール(install_requirements/install_torch)が未完了の途中状態(venv作成
        直後など)で「起動」可能と誤判定し、起動直後に必要パッケージ未導入でクラッシュ→ボタンが「起動」へ
        戻る、という事象を防ぐ。
        """
        return (
            (self._settings.comfyui_dir / "main.py").exists()
            and self._settings.comfyui_python.exists()
            and self._settings.extra_model_paths_file.exists()
        )

    @property
    def progress(self) -> SetupProgress:
        return self._progress

    def start(self) -> SetupProgress:
        """セットアップを非同期で開始する。実行中なら現在の進捗を返す。"""
        if self._task is not None and not self._task.done():
            return self._progress
        # 8GB VRAM(NVIDIA/CUDA)前提のため、対応GPUが無ければ開始しない。
        if primary_gpu() is None:
            self._progress = SetupProgress(
                state=SetupRunState.error,
                error="対応GPU(NVIDIA)が検出できません。CUDA対応のNVIDIA GPUが必要です。",
            )
            return self._progress
        self._progress = SetupProgress(state=SetupRunState.running)
        self._task = asyncio.create_task(self._run())
        return self._progress

    async def shutdown(self) -> None:
        """実行中のセットアップタスクをキャンセルして回収する(子プロセス孤児化の防止)。"""
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass  # 期待されるキャンセル
            except Exception:
                logger.exception("セットアップタスクの回収中にエラーが発生しました")

    async def _run(self) -> None:
        try:
            for step in SETUP_STEPS:
                self._progress.current_step = step
                await self._run_step(step)
                self._progress.completed_steps.append(step)
            self._progress.current_step = None
            self._progress.state = SetupRunState.completed
        except Exception as exc:  # 失敗は状態に記録(握りつぶさない)
            self._progress.state = SetupRunState.error
            self._progress.error = str(exc)
            logger.exception("エンジンのセットアップに失敗しました")

    async def _run_step(self, step: SetupStep) -> None:
        if step is SetupStep.ensure_uv:
            await self._ensure_uv()
        elif step is SetupStep.fetch_comfyui:
            await self._fetch_comfyui()
        elif step is SetupStep.fetch_custom_nodes:
            await self._fetch_custom_nodes()
        elif step is SetupStep.install_requirements:
            await self._install_requirements()
        elif step is SetupStep.configure_paths:
            self._write_extra_model_paths()
        elif step is SetupStep.create_venv:
            # 既に venv があれば作り直さない。再セットアップのたびに torch 等を破棄・再取得すると
            # 復旧が重くなるため、構築済み(comfyui_python 存在)ならスキップして冪等にする
            # (他の fetch_* ステップと同じ方針)。これが無いと、install_torch/install_requirements の
            # 途中失敗後の再実行が create_venv で恒久的に失敗する(data_dir 手動削除まで復旧不能)。
            if not self._settings.comfyui_python.exists():
                # 中断で残った不完全な venv ディレクトリ(python.exe 欠落)があれば削除してから作り直す。
                # uv の --clear に頼ると古い system uv(<0.8、開発機で PATH の uv を使う場合)で
                # 「unexpected argument」となり恒久失敗するため、Python 側で掃除して版非依存にする
                # (comfyui_python が無い=この分岐でしか消さないので、健全な venv/torch は壊さない)。
                venv_dir = self._settings.comfyui_venv_dir
                if venv_dir.exists():
                    await asyncio.to_thread(shutil.rmtree, venv_dir, ignore_errors=True)
                await self._run_subprocess(self._command_for(step))
        else:
            await self._run_subprocess(self._command_for(step))

    def uv_executable(self) -> str:
        """使用する uv のパス(runtime配下優先、無ければシステムPATH)。"""
        if self._settings.uv_path.exists():
            return str(self._settings.uv_path)
        system_uv = shutil.which("uv")
        if system_uv is not None:
            return system_uv
        raise RuntimeError("uv が見つかりません(ensure_uv 未完了)")

    def _subprocess_env(self) -> dict[str, str]:
        """子プロセスに渡す環境変数を返す。

        uv のキャッシュ・Python本体・HuggingFaceホームを data_dir 配下へ向ける。
        恒久的な環境変数変更(setx等)は行わず、起動する子プロセスにのみ適用するため、
        アンインストール(data_dir削除)で痕跡が残らない。
        """
        env = dict(os.environ)
        env["UV_CACHE_DIR"] = str(self._settings.uv_cache_dir)
        env["UV_PYTHON_INSTALL_DIR"] = str(self._settings.uv_python_dir)
        # HuggingFace 系キャッシュ(hub/assets/xet)を data_dir 配下へ一元固定する(env_isolation)。
        # これらは HF_HOME より優先されるため、ユーザー環境の残存値による data_dir 外漏れを防ぐ。
        env.update(hf_cache_env(self._settings))
        env.pop("HUGGINGFACE_HUB_CACHE", None)
        return env

    def _command_for(self, step: SetupStep) -> list[str]:
        """subprocessで実行するステップのコマンドを組み立てる。"""
        settings = self._settings
        uv = self.uv_executable()
        if step is SetupStep.create_venv:
            # --clear は付けない(古い system uv で未対応)。不完全な既存 venv は _run_step 側で事前に
            # rmtree してから本コマンドを実行するため、ここではまっさらなディレクトリへ作成する。
            return [uv, "venv", str(settings.comfyui_venv_dir), "--python", "3.12"]
        if step is SetupStep.install_torch:
            return [
                uv,
                "pip",
                "install",
                "--python",
                str(settings.comfyui_python),
                # DynamicVRAM 要件を満たすため下限を 2.8 に固定する。
                # torchvision/torchaudio はバージョン解決でこれに整合するものが選ばれる。
                "torch>=2.8",
                "torchvision",
                "torchaudio",
                "--index-url",
                TORCH_INDEX_URL,
            ]
        raise ValueError(f"subprocess非対象のステップです: {step}")

    def _pip_install_base(self) -> list[str]:
        """`uv pip install --python <comfyui_python>` までの共通引数。"""
        return [
            self.uv_executable(),
            "pip",
            "install",
            "--python",
            str(self._settings.comfyui_python),
        ]

    async def _install_requirements(self) -> None:
        """ComfyUI本体・各カスタムノード・追加依存を順にインストールする。"""
        settings = self._settings
        # 1) ComfyUI本体
        await self._run_subprocess(
            [*self._pip_install_base(), "-r", str(settings.comfyui_dir / "requirements.txt")]
        )
        # 2) 各カスタムノードのrequirements.txt(存在するもののみ)
        nodes_dir = settings.comfyui_dir / "custom_nodes"
        for name, _url in CUSTOM_NODES:
            req = nodes_dir / name / "requirements.txt"
            if req.exists():
                await self._run_subprocess([*self._pip_install_base(), "-r", str(req)])
        # 3) 顔固定/背景除去で必須の追加依存(NVIDIA向け onnxruntime-gpu 等)
        await self._run_subprocess([*self._pip_install_base(), *_EXTRA_PIP_PACKAGES])

    async def _ensure_uv(self) -> None:
        """uv を確保する(既に存在/PATHにあれば何もせず、無ければGitHubから取得)。"""
        if self._settings.uv_path.exists() or shutil.which("uv") is not None:
            return
        self._settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        archive = await self._download_to_cache(_UV_ZIP_URL, "uv.zip")
        await asyncio.to_thread(self._extract_zip_file, archive, self._settings.runtime_dir)
        archive.unlink(missing_ok=True)

    async def _fetch_comfyui(self) -> None:
        """ComfyUI本体を取得する(git非依存・zip展開)。既に存在すればスキップ。"""
        if (self._settings.comfyui_dir / "main.py").exists():
            return
        self._settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        archive = await self._download_to_cache(_COMFYUI_ZIP_URL, "comfyui.zip")
        await asyncio.to_thread(
            self._extract_repo_zip_file, archive, self._settings.comfyui_dir
        )
        archive.unlink(missing_ok=True)

    async def _fetch_custom_nodes(self) -> None:
        """カスタムノードを取得する(git非依存・zip展開)。既に存在するものはスキップ。"""
        nodes_dir = self._settings.comfyui_dir / "custom_nodes"
        nodes_dir.mkdir(parents=True, exist_ok=True)
        for name, url in CUSTOM_NODES:
            dest = nodes_dir / name
            if dest.exists():
                continue
            archive = await self._download_to_cache(url, f"{name}.zip")
            await asyncio.to_thread(self._extract_repo_zip_file, archive, dest)
            archive.unlink(missing_ok=True)

    async def _download_to_cache(self, url: str, filename: str) -> Path:
        """url を cache_dir 配下の一時ファイルへレジューム付きでダウンロードして返す。

        全体をメモリに載せず逐次保存する。接続/読み取りに上限を設け、ストール時は
        リトライ(続きから再開)で回復させる。展開後は呼び出し側で一時ファイルを削除する。
        """
        self._settings.cache_dir.mkdir(parents=True, exist_ok=True)
        dest = self._settings.cache_dir / filename
        timeout = httpx.Timeout(30.0, read=60.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            await download_with_resume(client, url, dest)
        return dest

    def _extract_zip_file(self, archive_path: Path, dest_dir: Path) -> None:
        with zipfile.ZipFile(archive_path) as archive:
            safe_extractall(archive, dest_dir)

    def _extract_repo_zip_file(self, archive_path: Path, dest: Path) -> None:
        """GitHubアーカイブ(単一ルート <repo>-<ref>/...)を展開し dest へ移動する。"""
        tmp_dir = dest.parent / f"_{dest.name}_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            # GitHub アーカイブは単一ルート <repo>-<ref>/ を持つ前提。先頭エントリ(names[0])依存だと、
            # 名前順が異なる/複数トップ/ルート直下ファイルの zip で誤展開(存在しないパスや tmp_dir 自体
            # の move)になる。全エントリの先頭セグメントが1種類であることを検証して唯一のルートを決める。
            roots = {n.split("/", 1)[0] for n in names if n.strip("/").strip()}
            if len(roots) != 1:
                raise RuntimeError(
                    f"想定外のアーカイブ構造です(単一ルートディレクトリでない): {archive_path.name}"
                )
            root_name = next(iter(roots))
            safe_extractall(archive, tmp_dir)

        extracted_root = tmp_dir / root_name
        if not extracted_root.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f"アーカイブの展開ルートが見つかりません: {root_name}")
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extracted_root), str(dest))
        shutil.rmtree(tmp_dir, ignore_errors=True)

    async def _run_subprocess(self, command: list[str]) -> None:
        logger.info("セットアップ実行: %s", " ".join(command))
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=self._subprocess_env(),
        )
        try:
            if proc.stdout is not None:
                # 行単位(readline)で読むと、改行なしで既定バッファ上限(64KiB)を超える出力
                # (ネイティブビルドの長大なコマンド行や \r ベースの進捗描画等)で StreamReader が
                # ValueError を送出し、finally で稼働中の子プロセスまで terminate してセットアップを
                # 異常終了させてしまう。診断ログ目的のため固定チャンクで読み、行境界にはこだわらない。
                while True:
                    chunk = await proc.stdout.read(65536)
                    if not chunk:
                        break
                    logger.info("[setup] %s", chunk.decode("utf-8", errors="replace").rstrip())
            return_code = await proc.wait()
            if return_code != 0:
                raise RuntimeError(
                    f"コマンドが失敗しました(code={return_code}): {' '.join(command)}"
                )
        finally:
            # 中断(アプリ終了/タスクキャンセル)時に子プロセス(uv/pip等)を孤児化させない。
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except Exception:
                    proc.kill()
                    # kill後の回収/トランスポートclose を保証(失敗は無視)
                    with contextlib.suppress(Exception):
                        await proc.wait()

    def _write_extra_model_paths(self) -> None:
        self._settings.comfyui_dir.mkdir(parents=True, exist_ok=True)
        content = build_extra_model_paths_yaml(self._settings.models_dir)
        self._settings.extra_model_paths_file.write_text(content, encoding="utf-8")
