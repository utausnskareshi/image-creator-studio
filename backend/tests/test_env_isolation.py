"""バックエンドプロセスのキャッシュ隔離(env_isolation)の単体テスト。

backend 自身の hf_hub_download が Xet キャッシュ/ログを ~/.cache/huggingface へ漏らさないよう、
HF 系(hub/assets/xet)と torch/mpl/u2net を data_dir 配下へ固定することを検証する。
"""

from __future__ import annotations

import os
from pathlib import Path

from ics_backend.config import Settings
from ics_backend.env_isolation import apply_backend_isolation, hf_cache_env


def test_hf_cache_env_points_into_data_dir(tmp_path: Path) -> None:
    """HF 系キャッシュ(hub/assets/xet)がすべて data_dir 配下(HF_HOME 配下)を指すこと。"""
    settings = Settings(data_dir=tmp_path)
    env = hf_cache_env(settings)
    assert env["HF_HOME"] == str(settings.hf_home_dir)
    assert env["HF_HUB_CACHE"] == str(settings.hf_home_dir / "hub")
    assert env["HF_ASSETS_CACHE"] == str(settings.hf_home_dir / "assets")
    assert env["HF_XET_CACHE"] == str(settings.hf_home_dir / "xet")
    for value in env.values():
        assert value.startswith(str(settings.data_dir))


def test_apply_backend_isolation_sets_env_and_drops_legacy(tmp_path: Path) -> None:
    """apply_backend_isolation が os.environ を data_dir 配下へ向け、旧名を除去すること。

    ユーザー環境に残った HUGGINGFACE_HUB_CACHE/HF_HOME(外部パス)を模し、適用後に
    data_dir 配下へ上書きされ、旧名が除去されることを確認する。os.environ は全体を
    退避・復元してテスト間の汚染を防ぐ。
    """
    settings = Settings(data_dir=tmp_path)
    saved = dict(os.environ)
    try:
        os.environ["HUGGINGFACE_HUB_CACHE"] = "D:/leak"
        os.environ["HF_HOME"] = "D:/leak/hf"

        apply_backend_isolation(settings)

        assert os.environ["HF_HOME"] == str(settings.hf_home_dir)
        assert os.environ["HF_HUB_CACHE"] == str(settings.hf_home_dir / "hub")
        assert os.environ["HF_ASSETS_CACHE"] == str(settings.hf_home_dir / "assets")
        assert os.environ["HF_XET_CACHE"] == str(settings.hf_home_dir / "xet")
        assert os.environ["U2NET_HOME"] == str(settings.u2net_home_dir)
        assert os.environ["TORCH_HOME"] == str(settings.torch_home_dir)
        assert os.environ["MPLCONFIGDIR"] == str(settings.mpl_config_dir)
        # HF_HOME より優先される旧名は除去され、外部パス(D:/leak)が残らないこと。
        assert "HUGGINGFACE_HUB_CACHE" not in os.environ
    finally:
        os.environ.clear()
        os.environ.update(saved)
