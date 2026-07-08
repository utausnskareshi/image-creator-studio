"""ComfyProcessManager の起動引数組み立てテスト(プロセス起動はしない)。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import cast

import pytest

from ics_backend.app_config import write_low_memory_mode
from ics_backend.comfy.process import ComfyProcessManager
from ics_backend.config import Settings


def _prepare(settings: Settings) -> ComfyProcessManager:
    """build_args の存在チェックを満たすダミーの main.py / python.exe を用意する。"""
    settings.comfyui_dir.mkdir(parents=True, exist_ok=True)
    (settings.comfyui_dir / "main.py").write_text("", encoding="utf-8")
    settings.comfyui_python.parent.mkdir(parents=True, exist_ok=True)
    settings.comfyui_python.write_text("", encoding="utf-8")
    return ComfyProcessManager(settings)


def test_build_args_has_required_flags(tmp_path: Path) -> None:
    """接続先・モデルパス・出力先の必須フラグが含まれる。"""
    mgr = _prepare(Settings(data_dir=tmp_path))
    args = mgr.build_args()

    assert "--listen" in args
    assert "--port" in args
    assert "--extra-model-paths-config" in args
    assert "--output-directory" in args


def test_build_args_omits_vram_flags(tmp_path: Path) -> None:
    """VRAM管理は DynamicVRAM に委ねるため、VRAM関連フラグは付与しない。"""
    mgr = _prepare(Settings(data_dir=tmp_path))
    args = mgr.build_args()

    assert "--lowvram" not in args
    assert "--reserve-vram" not in args
    assert "--novram" not in args
    assert "--highvram" not in args


def test_build_args_low_memory_mode_adds_cache_none(tmp_path: Path) -> None:
    """低メモリモード(opt-in)有効時のみ build_args に --cache-none が付与される。"""
    settings = Settings(data_dir=tmp_path)
    mgr = _prepare(settings)
    # 既定(無効)では付与されない。
    assert "--cache-none" not in mgr.build_args()
    # 有効化すると付与される(反映には ComfyUI 再起動=build_args 再評価が必要)。
    write_low_memory_mode(settings, True)
    assert "--cache-none" in mgr.build_args()


def test_build_env_redirects_caches_into_data_dir(tmp_path: Path) -> None:
    """二次モデル/各種キャッシュの保存先がすべて data_dir 配下へ向くこと(痕跡を残さない要件)。"""
    settings = Settings(data_dir=tmp_path)
    env = ComfyProcessManager(settings)._build_env()

    expected = {
        "HF_HOME": settings.hf_home_dir,
        "U2NET_HOME": settings.u2net_home_dir,
        "AUX_ANNOTATOR_CKPTS_PATH": settings.aux_ckpts_dir,
        "TORCH_HOME": settings.torch_home_dir,
        "MPLCONFIGDIR": settings.mpl_config_dir,
    }
    for name, path in expected.items():
        assert env[name] == str(path)
        # data_dir 配下であること(アンインストールで一括削除できる)
        assert str(path).startswith(str(settings.data_dir))


def test_build_env_isolates_hf_hub_cache_and_drops_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF_HUB_CACHE を data_dir 配下(HF_HOME/hub)へ固定し、旧名 HUGGINGFACE_HUB_CACHE を除去すること。

    huggingface_hub は HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE を HF_HOME より優先するため、
    ユーザー環境に旧名が残っていると二次モデルが data_dir 外へ保存され完全アンインストールが破綻する。
    たとえ os.environ に HUGGINGFACE_HUB_CACHE が存在しても、_build_env の返り値からは pop 済み
    であることを検証する(痕跡を残さない要件)。
    """
    # ユーザー環境に旧名が残っている状況を再現する。
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "D:/leak")

    settings = Settings(data_dir=tmp_path)
    env = ComfyProcessManager(settings)._build_env()

    # HF_HUB_CACHE は HF_HOME/hub(= data_dir 配下)へ固定される。
    assert env["HF_HUB_CACHE"] == str(settings.hf_home_dir / "hub")
    assert env["HF_HUB_CACHE"].startswith(str(settings.data_dir))
    # assets / xet キャッシュも data_dir 配下へ固定される。
    assert env["HF_ASSETS_CACHE"] == str(settings.hf_home_dir / "assets")
    assert env["HF_XET_CACHE"] == str(settings.hf_home_dir / "xet")
    # 旧名は返り値に含まれない(pop 済み)。os.environ の "D:/leak" が漏れないこと。
    assert "HUGGINGFACE_HUB_CACHE" not in env
    # HF_HOME 自体も data_dir 配下へ向く。
    assert env["HF_HOME"] == str(settings.hf_home_dir)
    assert env["HF_HOME"].startswith(str(settings.data_dir))


class _FakeProc:
    """terminate で OSError を投げる擬似プロセス(稼働中扱い)。stop() のリーク耐性テスト用。"""

    def poll(self) -> None:
        return None  # 稼働中

    def terminate(self) -> None:
        raise OSError("terminate failed")

    def wait(self, *args: object, **kwargs: object) -> int:
        return 0

    def kill(self) -> None:
        pass


def test_stop_releases_handles_even_on_terminate_error(tmp_path: Path) -> None:
    """terminate が例外を投げても、プロセス参照とログハンドルを必ず解放する(リーク防止)。

    ハンドルが残るとアンインストール時にログを削除できずロックが残るため、stop() は失敗時も
    finally で確実に閉じる。
    """
    mgr = ComfyProcessManager(Settings(data_dir=tmp_path))
    log_file = (tmp_path / "comfyui.log").open("ab")
    mgr._process = cast("subprocess.Popen[bytes]", _FakeProc())
    mgr._log_file = log_file

    mgr.stop()  # terminate の OSError を伝播させないこと

    # stop() が参照とハンドルを解放したこと(cast 由来の型ナローイングを避け object で受ける)。
    assert cast("object", mgr._process) is None
    assert cast("object", mgr._log_file) is None
    assert log_file.closed


class _StubbornProc:
    """terminate は受けるが wait が TimeoutExpired を投げ、kill へ昇格させる擬似プロセス。"""

    def __init__(self) -> None:
        self.killed = False

    def poll(self) -> None:
        return None  # 稼働中

    def terminate(self) -> None:
        pass

    def wait(self, *args: object, **kwargs: object) -> int:
        raise subprocess.TimeoutExpired(cmd="comfyui", timeout=10)

    def kill(self) -> None:
        self.killed = True


def test_stop_escalates_to_kill_on_wait_timeout(tmp_path: Path) -> None:
    """wait が TimeoutExpired の場合、stop() は kill へ昇格し、参照/ハンドルを確実に解放する。"""
    mgr = ComfyProcessManager(Settings(data_dir=tmp_path))
    proc = _StubbornProc()
    log_file = (tmp_path / "comfyui.log").open("ab")
    mgr._process = cast("subprocess.Popen[bytes]", proc)
    mgr._log_file = log_file

    mgr.stop()

    assert proc.killed is True
    assert cast("object", mgr._process) is None
    assert log_file.closed
