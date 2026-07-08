"""バックエンド自身および子プロセス(ComfyUI/uv)へ適用するキャッシュ隔離の一元管理。

HuggingFace/torch/matplotlib/u2net 等のライブラリは既定でユーザーのホーム(~/.cache 等)へ
キャッシュを作り、data_dir 外に痕跡を残す(=完全アンインストール要件に反する)。これらを
すべて data_dir 配下へ固定する環境変数を一箇所で定義し、以下の3経路から共通に適用する:

- バックエンドプロセス自身(apply_backend_isolation): backend は hf_hub_download でモデルを
  取得するため、HF 系キャッシュ(特に Xet のチャンク/ログ)が ~/.cache/huggingface へ漏れる。
- ComfyUI 子プロセス(comfy.process._build_env): DWPose 等の二次モデル取得。
- uv/pip 子プロセス(bootstrap._subprocess_env): 依存導入。

一元化により、経路ごとに設定漏れ(=隔離漏れ)が生じるのを防ぐ。
"""

from __future__ import annotations

import os

from .config import Settings


def hf_cache_env(settings: Settings) -> dict[str, str]:
    """HuggingFace 系キャッシュ(hub/assets/xet)を data_dir 配下へ固定する env を返す。

    HF_HUB_CACHE/HF_ASSETS_CACHE/HF_XET_CACHE は HF_HOME 由来の既定を上書きしうるため、
    ユーザー環境の残存値による漏れを防ぐべく明示的に data_dir 配下へ向ける。
    """
    hf = settings.hf_home_dir
    return {
        "HF_HOME": str(hf),
        "HF_HUB_CACHE": str(hf / "hub"),
        "HF_ASSETS_CACHE": str(hf / "assets"),
        "HF_XET_CACHE": str(hf / "xet"),
    }


def apply_backend_isolation(settings: Settings) -> None:
    """バックエンドプロセス自身の os.environ にキャッシュ隔離を適用する。

    backend は hf_hub_download でモデルを取得するため、HF 系キャッシュ(特に Xet の
    チャンク/ログ)が data_dir 外へ漏れないよう huggingface_hub の利用前に設定する。
    torch/matplotlib/u2net も将来のライブラリ利用に備え data_dir 配下へ向ける。
    HF_HOME より優先される旧名 HUGGINGFACE_HUB_CACHE は data_dir 外を指しうるため除去する。
    """
    os.environ.update(hf_cache_env(settings))
    os.environ["U2NET_HOME"] = str(settings.u2net_home_dir)
    os.environ["TORCH_HOME"] = str(settings.torch_home_dir)
    os.environ["MPLCONFIGDIR"] = str(settings.mpl_config_dir)
    os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
