"""内蔵ComfyUIプロセスのライフサイクル管理。

ComfyUI本体(data_dir/runtime/comfyui)を専用venvのPythonで起動する。
8GB VRAM向けに省メモリフラグを付与し、出力先・モデルパスを data_dir 配下へ向ける。
起動失敗の調査のため、ComfyUIの標準出力/エラーをログファイルへ保存する。
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import IO

from ..app_config import read_low_memory_mode
from ..config import Settings
from ..env_isolation import hf_cache_env
from ..insightface_setup import ensure_insightface_models

logger = logging.getLogger(__name__)

# Windowsでコンソールウィンドウを出さないフラグ(CREATE_NO_WINDOW)
_CREATE_NO_WINDOW = 0x0800_0000

# comfyui.log のローテート設定(長期使用での肥大化防止)。1ファイル上限と保持世代数。
# backend.log と同方針: 再起動をまたいだ合計で最大 5MB×(1+3) ≈ 20MB に抑える
# (単一の連続稼働セッション中はサイズ上限を保証しない)。
_COMFY_LOG_MAX_BYTES = 5 * 1024 * 1024
_COMFY_LOG_BACKUP_COUNT = 3


class ComfyNotInstalledError(RuntimeError):
    """ComfyUI本体またはそのPython環境が未セットアップであることを表す。"""


class ComfyProcessManager:
    """ComfyUIプロセスの起動・停止・状態管理を担う。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._process: subprocess.Popen[bytes] | None = None
        self._log_file: IO[bytes] | None = None
        # start()/stop() は API から to_thread 経由で別スレッド実行されるため、両者を直列化して
        # is_running 判定と _process/_log_file 代入の間の競合(二重起動・ハンドルリーク)を防ぐ。
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        """ComfyUIプロセスが起動中かどうか。"""
        return self._process is not None and self._process.poll() is None

    def _main_script(self) -> Path:
        comfy_main = self._settings.comfyui_dir / "main.py"
        if not comfy_main.exists():
            raise ComfyNotInstalledError(
                f"ComfyUI本体が見つかりません: {comfy_main}. "
                "先に『エンジンのセットアップ』を実行してください。"
            )
        return comfy_main

    def _python(self) -> Path:
        python = self._settings.comfyui_python
        if not python.exists():
            raise ComfyNotInstalledError(
                f"ComfyUI用のPythonが見つかりません: {python}. "
                "先に『エンジンのセットアップ』を実行してください。"
            )
        return python

    def build_args(self) -> list[str]:
        """ComfyUI起動コマンドを組み立てる。

        VRAM管理は ComfyUI の DynamicVRAM(2026-03以降は既定で有効、要PyTorch2.8+)に
        委ねる方針のため、--lowvram / --reserve-vram 等のVRAM関連フラグは付与しない。
        起動に必要な接続先・モデルパス・出力先を渡す。加えて、低メモリモード(opt-in)が有効な
        ときのみ --cache-none を付与する。
        """
        settings = self._settings
        args = [
            str(self._python()),
            str(self._main_script()),
            "--listen",
            settings.comfy_host,
            "--port",
            str(settings.comfy_port),
            # モデル格納先(data_dir/models)をComfyUIへ教える
            "--extra-model-paths-config",
            str(settings.extra_model_paths_file),
            # 生成物の出力先も data_dir 配下へ集約(アンインストールで一括削除)
            "--output-directory",
            str(settings.outputs_dir),
        ]
        # 低メモリモード(opt-in): ノード実行結果をRAMにキャッシュしない。8GB VRAM機に多い低RAM
        # 環境で、DynamicVRAM のオフロード先RAMの枯渇→スワップ/フリーズを避ける(速度は犠牲)。
        if read_low_memory_mode(settings):
            args.append("--cache-none")
        return args

    def _build_env(self) -> dict[str, str]:
        """ComfyUI子プロセスへ渡す環境変数。

        ノードが実行時に取得する二次モデル(rembg の u2net、controlnet_aux の DWPose 等)の
        保存先を data_dir 配下へ向け、アンインストール(data_dir 削除)で痕跡が残らないようにする。
        既定では ~/.u2net や ~/.cache/huggingface 等の data_dir 外へ保存されてしまうため明示する。
        """
        env = dict(os.environ)
        # HuggingFace 系キャッシュ(hub/assets/xet)を data_dir 配下へ一元固定する(env_isolation)。
        # これらは HF_HOME より優先されるため、ユーザー環境の残存値が二次モデル(DWPose等)を
        # data_dir 外へ保存し完全アンインストールを破綻させるのを防ぐ。旧名は除去する。
        env.update(hf_cache_env(self._settings))
        env.pop("HUGGINGFACE_HUB_CACHE", None)
        env["U2NET_HOME"] = str(self._settings.u2net_home_dir)
        # comfyui_controlnet_aux(DWPose等)の二次モデル保存先を短いパスへ向ける。
        # 既定の深い ckpts 配下では HF の .incomplete 一時ファイルのパスが Windows の MAX_PATH(260文字)に
        # 達し DL に失敗する(実機で確認)。短いパスにして上限を回避する。
        env["AUX_ANNOTATOR_CKPTS_PATH"] = str(self._settings.aux_ckpts_dir)
        # PyTorch(torch.hub)・matplotlib のキャッシュも data_dir 配下へ隔離する。
        # 既定では ~/.cache/torch・~/.matplotlib に残り、アンインストールで消えないため。
        env["TORCH_HOME"] = str(self._settings.torch_home_dir)
        env["MPLCONFIGDIR"] = str(self._settings.mpl_config_dir)
        return env

    def _ensure_insightface_models(self) -> None:
        """InstantID(顔)用 InsightFace antelopev2 を ComfyUI 標準 models 配下へ配置(自己修復)。

        実体は insightface_setup.ensure_insightface_models。ComfyUI 起動時に加え、顔生成の
        投入直前(GenerationService.submit_face)からも呼ばれ、起動後にモデルを導入した場合にも
        配置が追随する。
        """
        ensure_insightface_models(self._settings)

    def _rotate_comfy_log(self, log_path: Path) -> None:
        """comfyui.log が上限超過なら世代をずらしてローテートする(肥大化防止)。

        RotatingFileHandler と同方式: comfyui.log -> .1 -> .2 -> .3(最古は削除)。
        ComfyUI は起動時に開いた fd へプロセス寿命中ずっと追記し続け、パスを再オープンしない。
        本回転は start() の各起動時に1回だけ実行されるため、単一の連続稼働セッション中の
        サイズ上限は保証せず、再起動をまたいだ comfyui.log 系列の合計サイズを抑えることを目的とする。
        ローテート失敗(ロック等)は致命的でないため警告のみで継続する。
        """
        try:
            if not log_path.exists() or log_path.stat().st_size < _COMFY_LOG_MAX_BYTES:
                return
            oldest = log_path.parent / f"{log_path.name}.{_COMFY_LOG_BACKUP_COUNT}"
            if oldest.exists():
                oldest.unlink()
            for i in range(_COMFY_LOG_BACKUP_COUNT - 1, 0, -1):
                src = log_path.parent / f"{log_path.name}.{i}"
                if src.exists():
                    src.replace(log_path.parent / f"{log_path.name}.{i + 1}")
            log_path.replace(log_path.parent / f"{log_path.name}.1")
        except OSError as exc:
            logger.warning("comfyui.log のローテートに失敗しました: %s", exc)

    def start(self) -> None:
        """ComfyUIを起動する(未セットアップなら ComfyNotInstalledError)。

        start/stop は to_thread 経由で別スレッドから呼ばれ得るため _lock で直列化する
        (is_running 判定と _process/_log_file 代入の間の TOCTOU による二重起動・ハンドルリークを防ぐ)。
        """
        with self._lock:
            if self.is_running:
                logger.info("ComfyUIは既に起動しています")
                return
            # 直前の起動で残ったログハンドルがあれば閉じる(異常終了後の再起動対策)。
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None
            args = self.build_args()
            logger.info("ComfyUIを起動します: %s", " ".join(args))
            self._settings.outputs_dir.mkdir(parents=True, exist_ok=True)
            self._settings.logs_dir.mkdir(parents=True, exist_ok=True)
            # 二次モデルの保存先(data_dir 配下)を用意してから起動する。
            self._settings.hf_home_dir.mkdir(parents=True, exist_ok=True)
            self._settings.u2net_home_dir.mkdir(parents=True, exist_ok=True)
            self._settings.aux_ckpts_dir.mkdir(parents=True, exist_ok=True)
            self._settings.torch_home_dir.mkdir(parents=True, exist_ok=True)
            self._settings.mpl_config_dir.mkdir(parents=True, exist_ok=True)
            # InstantID(顔)用 InsightFace モデルを ComfyUI 標準 models 配下へ配置(自己修復)。
            self._ensure_insightface_models()

            # 起動失敗(CUDA不整合・依存欠落等)の調査のため出力をログファイルへ保存する。
            # 長期使用での肥大化を防ぐため、起動のたびに上限超過していればローテートする。
            # ハンドルはプロセス寿命中保持し、stop()で閉じる。
            log_path = self._settings.logs_dir / "comfyui.log"
            self._rotate_comfy_log(log_path)
            log_file = log_path.open("ab")
            self._log_file = log_file

            creationflags = _CREATE_NO_WINDOW if sys.platform == "win32" else 0
            try:
                self._process = subprocess.Popen(
                    args,
                    cwd=str(self._settings.comfyui_dir),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                    # 二次モデルのDL先を data_dir 配下へ向ける(HF_HOME/U2NET_HOME)。
                    env=self._build_env(),
                )
            except OSError:
                # 起動失敗時にログファイルハンドルをリークさせない(アンインストール時のロック防止)。
                log_file.close()
                self._log_file = None
                raise

    def stop(self) -> None:
        """ComfyUIプロセスを停止し、ログファイルを閉じる(失敗時も参照/ハンドルを確実に解放)。

        start() と同じ _lock で直列化し、停止処理中に別スレッドの start() が割り込んで新プロセスを
        起動→本メソッドの finally がそれを None で上書きして孤児化する競合を防ぐ。
        """
        with self._lock:
            try:
                if self._process is not None and self._process.poll() is None:
                    logger.info("ComfyUIプロセスを停止します")
                    try:
                        self._process.terminate()
                        try:
                            self._process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            logger.warning("正常終了しないため強制終了します")
                            self._process.kill()
                            # kill() 後にプロセスを回収する。TerminateProcess は非同期のため、
                            # wait しないまま『停止完了』を返すとポート(comfy_port)や comfyui.log の
                            # ハンドルが残存し、直後の再起動でポートbind失敗・ログ回転失敗になりうる。
                            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                                self._process.wait(timeout=10)
                    except OSError:
                        logger.warning("ComfyUIプロセスの停止に失敗しましたが継続します", exc_info=True)
            finally:
                # terminate/kill の成否に関わらず参照とログハンドルを必ず解放する。ハンドルが残ると
                # アンインストール時にログを削除できずロックが残るため、ここで確実に閉じる。
                self._process = None
                if self._log_file is not None:
                    with contextlib.suppress(OSError):
                        self._log_file.close()
                    self._log_file = None
