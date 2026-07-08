"""アプリ全体の設定。

環境変数(接頭辞 ICS_)または .env から読み込む。
データ配置はすべて data_dir 配下に集約し、アプリ本体(インストーラ)とは分離する。
これにより「アプリは軽量・モデル等は別途DL」という方針を実現する。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    """OS既定のデータ配置先を返す。

    Windows では %LOCALAPPDATA%\\ImageCreatorStudio を使う。
    取得できない環境ではホーム直下にフォールバックする。
    """
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ImageCreatorStudio"
    return Path.home() / ".image-creator-studio"


class Settings(BaseSettings):
    """アプリ設定値。各値は環境変数 ICS_<NAME> で上書きできる。"""

    model_config = SettingsConfigDict(
        env_prefix="ICS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- オーケストレーション層(FastAPI) ---
    host: str = "127.0.0.1"
    port: int = 8787

    # --- 内蔵ComfyUI(ヘッドレス) ---
    comfy_host: str = "127.0.0.1"
    comfy_port: int = 8188

    # --- プロンプト生成LLM(内蔵 llama.cpp サーバ・CPU) ---
    llm_host: str = "127.0.0.1"
    llm_port: int = 8799

    # --- データ配置ルート ---
    data_dir: Path = Field(default_factory=_default_data_dir)

    # --- ログ ---
    log_level: str = "INFO"

    # ===== 派生パス（data_dir 配下に統一） =====
    @property
    def models_dir(self) -> Path:
        """チェックポイント/LoRA/ControlNet等のモデル格納先。"""
        return self.data_dir / "models"

    @property
    def outputs_dir(self) -> Path:
        """生成画像/動画の出力先。"""
        return self.data_dir / "outputs"

    @property
    def cache_dir(self) -> Path:
        """ダウンロード途中ファイル等のキャッシュ。"""
        return self.data_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        """ログファイルの出力先。"""
        return self.data_dir / "logs"

    @property
    def runtime_dir(self) -> Path:
        """Python実行環境・ComfyUI本体など実行基盤の配置先。

        モデルや生成物だけでなく実行環境も data_dir 配下に集約することで、
        アンインストール時に data_dir ごと削除すれば完全に消去できる設計とする。
        """
        return self.data_dir / "runtime"

    @property
    def comfyui_dir(self) -> Path:
        """内蔵ComfyUI本体の配置先(実行基盤として runtime 配下に置く)。"""
        return self.runtime_dir / "comfyui"

    @property
    def comfyui_venv_dir(self) -> Path:
        """ComfyUI専用のPython仮想環境ディレクトリ。"""
        return self.runtime_dir / "comfyui-venv"

    @property
    def comfyui_python(self) -> Path:
        """ComfyUIを起動するPython実行ファイル(Windows venv構成)。"""
        return self.comfyui_venv_dir / "Scripts" / "python.exe"

    @property
    def uv_path(self) -> Path:
        """ブートストラップに使う uv 実行ファイル(runtime配下に配置)。"""
        return self.runtime_dir / "uv.exe"

    @property
    def uv_cache_dir(self) -> Path:
        """uv のホイールキャッシュ配置先。

        既定では %LOCALAPPDATA%\\uv\\cache に作られ data_dir 外に残ってしまうため、
        明示的に data_dir 配下へ向けてアンインストールで完全削除できるようにする。
        """
        return self.runtime_dir / "uv-cache"

    @property
    def uv_python_dir(self) -> Path:
        """uv が取得する Python 本体の配置先(同上の理由で data_dir 配下に閉じ込める)。"""
        return self.runtime_dir / "uv-python"

    @property
    def hf_home_dir(self) -> Path:
        """HuggingFace のホーム(キャッシュ)配置先(data_dir 配下)。"""
        return self.cache_dir / "huggingface"

    @property
    def u2net_home_dir(self) -> Path:
        """rembg(背景除去)が使う u2net モデルの配置先(data_dir 配下)。

        rembg は既定で ~/.u2net に重みを保存し data_dir 外へ残ってしまうため、
        U2NET_HOME をここへ向けて隔離する(アンインストールで完全削除できるようにする)。
        カタログの u2net-rembg(dest_subdir=u2net)の配置先と一致させる。
        """
        return self.models_dir / "u2net"

    @property
    def torch_home_dir(self) -> Path:
        """PyTorch(torch.hub 等)のキャッシュ配置先(data_dir 配下)。

        既定では ~/.cache/torch に保存され data_dir 外へ残るため、TORCH_HOME をここへ向けて
        隔離する(アンインストールで完全削除できるようにする)。
        """
        return self.cache_dir / "torch"

    @property
    def mpl_config_dir(self) -> Path:
        """matplotlib の設定/キャッシュ配置先(data_dir 配下)。

        既定では ~/.matplotlib 等へ作られ data_dir 外へ残るため、MPLCONFIGDIR をここへ向ける。
        """
        return self.cache_dir / "matplotlib"

    @property
    def aux_ckpts_dir(self) -> Path:
        """comfyui_controlnet_aux(DWPose等)が実行時に取得する二次モデルの配置先(data_dir 配下)。

        既定では custom_nodes/comfyui_controlnet_aux/ckpts 配下と深く、HuggingFace の再開用
        一時ファイル(.cache/huggingface/download/<長いハッシュ>.incomplete)のパスが Windows の
        MAX_PATH(260文字)に達して DL に失敗する(実機で当該エラーを確認)。短いパスへ向けて
        上限を回避しつつ data_dir 内に隔離する。AUX_ANNOTATOR_CKPTS_PATH 環境変数でノードに伝える。
        """
        return self.models_dir / "aux"

    @property
    def presets_dir(self) -> Path:
        """生成プリセット(パラメータ保存)の配置先。"""
        return self.data_dir / "presets"

    @property
    def llm_config_file(self) -> Path:
        """プロンプト生成用ローカルLLMの設定(使用モデルの選択)を保存するファイル。"""
        return self.data_dir / "llm_config.json"

    @property
    def app_config_file(self) -> Path:
        """アプリのユーザー設定(低メモリモード等)を保存するファイル。"""
        return self.data_dir / "app_config.json"

    @property
    def llamacpp_dir(self) -> Path:
        """プロンプト生成用 llama.cpp バイナリ(llama-server 等)の配置先(実行基盤)。"""
        return self.runtime_dir / "llamacpp"

    @property
    def extra_model_paths_file(self) -> Path:
        """ComfyUIにモデル格納先(data_dir/models)を教える設定ファイル。"""
        return self.comfyui_dir / "extra_model_paths.yaml"

    @property
    def comfy_base_url(self) -> str:
        """ComfyUIのベースURL。"""
        return f"http://{self.comfy_host}:{self.comfy_port}"

    def ensure_dirs(self) -> None:
        """必要なディレクトリを作成する（存在すれば何もしない）。"""
        for directory in (
            self.data_dir,
            self.models_dir,
            self.outputs_dir,
            self.cache_dir,
            self.logs_dir,
            self.hf_home_dir,
            self.u2net_home_dir,
            self.aux_ckpts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """設定のシングルトンを返す（プロセス内で1度だけ生成）。"""
    return Settings()
