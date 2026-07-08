"""ブートストラップのネットワーク非依存な単体テスト(純粋部分・コマンド組み立て)。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ics_backend.bootstrap import (
    CUSTOM_NODES,
    SETUP_STEPS,
    EngineBootstrapper,
    SetupStep,
    build_extra_model_paths_yaml,
)
from ics_backend.config import Settings


def test_extra_model_paths_contains_base(tmp_path: Path) -> None:
    """生成YAMLが base_path と主要カテゴリを含み、パスがスラッシュ区切りであること。"""
    content = build_extra_model_paths_yaml(tmp_path / "models")
    assert "base_path:" in content
    assert "checkpoints: checkpoints" in content
    assert "\\" not in content  # Windowsでもバックスラッシュを含まない


def test_setup_steps_order() -> None:
    """ステップ順序の先頭と末尾を固定する。"""
    assert SETUP_STEPS[0] is SetupStep.ensure_uv
    assert SETUP_STEPS[-1] is SetupStep.configure_paths


def test_is_ready_false_when_unbuilt(tmp_path: Path) -> None:
    bootstrapper = EngineBootstrapper(Settings(data_dir=tmp_path))
    assert bootstrapper.is_ready() is False


def test_command_for_create_venv(tmp_path: Path) -> None:
    """create_venv コマンドに venv と仮想環境ディレクトリが含まれること。"""
    settings = Settings(data_dir=tmp_path)
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    (settings.uv_path).write_bytes(b"")  # uv存在を満たす
    bootstrapper = EngineBootstrapper(settings)

    command = bootstrapper._command_for(SetupStep.create_venv)
    assert "venv" in command
    assert str(settings.comfyui_venv_dir) in command


def test_setup_steps_includes_custom_nodes() -> None:
    """カスタムノード取得が本体取得後・依存導入前に実行されること。"""
    assert SetupStep.fetch_custom_nodes in SETUP_STEPS
    idx = SETUP_STEPS.index
    assert idx(SetupStep.fetch_comfyui) < idx(SetupStep.fetch_custom_nodes)
    assert idx(SetupStep.fetch_custom_nodes) < idx(SetupStep.install_requirements)


def test_custom_nodes_defined() -> None:
    """ポーズ/顔固定/背景除去のカスタムノードがzip URL付きで定義されていること。"""
    names = {name for name, _ in CUSTOM_NODES}
    assert "comfyui_controlnet_aux" in names  # DWPreprocessor
    assert "ComfyUI_InstantID" in names  # InstantID系
    assert all(url.endswith(".zip") for _, url in CUSTOM_NODES)


def test_install_requirements_no_longer_command_for(tmp_path: Path) -> None:
    """install_requirements は複数コマンドのため _command_for の対象外であること。"""
    settings = Settings(data_dir=tmp_path)
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    (settings.uv_path).write_bytes(b"")
    bootstrapper = EngineBootstrapper(settings)

    with pytest.raises(ValueError):
        bootstrapper._command_for(SetupStep.install_requirements)


def test_command_for_install_torch(tmp_path: Path) -> None:
    """install_torch が torch>=2.8 とCUDAインデックスを含むこと(DynamicVRAM要件)。"""
    settings = Settings(data_dir=tmp_path)
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    settings.uv_path.write_bytes(b"")
    bootstrapper = EngineBootstrapper(settings)

    command = bootstrapper._command_for(SetupStep.install_torch)
    assert "torch>=2.8" in command
    assert any("download.pytorch.org/whl/cu12" in part for part in command)


def test_subprocess_env_isolates_caches_into_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """子プロセスの各種キャッシュ(uv/Python/HF)がすべて data_dir 配下へ向くこと(痕跡を残さない要件)。

    UV_CACHE_DIR/UV_PYTHON_INSTALL_DIR/HF_HOME/HF_HUB_CACHE を data_dir 配下へ固定し、
    旧名 HUGGINGFACE_HUB_CACHE は(ユーザー環境に残っていても)返り値から除去されることを検証する。
    """
    # ユーザー環境に旧名が残っている状況を再現する。
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "D:/leak")

    settings = Settings(data_dir=tmp_path)
    env = EngineBootstrapper(settings)._subprocess_env()

    expected = {
        "UV_CACHE_DIR": settings.uv_cache_dir,
        "UV_PYTHON_INSTALL_DIR": settings.uv_python_dir,
        "HF_HOME": settings.hf_home_dir,
        "HF_HUB_CACHE": settings.hf_home_dir / "hub",
        "HF_ASSETS_CACHE": settings.hf_home_dir / "assets",
        "HF_XET_CACHE": settings.hf_home_dir / "xet",
    }
    for name, path in expected.items():
        assert env[name] == str(path)
        # data_dir 配下であること(アンインストールで data_dir ごと一括削除できる)。
        assert str(path).startswith(str(settings.data_dir))
    # 旧名は返り値に含まれない(pop 済み)。os.environ の "D:/leak" が漏れないこと。
    assert "HUGGINGFACE_HUB_CACHE" not in env
