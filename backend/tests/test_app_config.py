"""アプリ設定(app_config: 低メモリモード)の永続化テスト。"""

from __future__ import annotations

import json
from pathlib import Path

from ics_backend.app_config import read_low_memory_mode, write_low_memory_mode
from ics_backend.config import Settings


def test_default_is_false(tmp_path: Path) -> None:
    """未設定(ファイル無し)なら低メモリモードは False。"""
    assert read_low_memory_mode(Settings(data_dir=tmp_path)) is False


def test_write_then_read_roundtrips(tmp_path: Path) -> None:
    """書込→読取で値が往復し、別インスタンス(=ファイル永続)でも読める。"""
    settings = Settings(data_dir=tmp_path)
    write_low_memory_mode(settings, True)
    assert read_low_memory_mode(settings) is True
    assert read_low_memory_mode(Settings(data_dir=tmp_path)) is True
    write_low_memory_mode(settings, False)
    assert read_low_memory_mode(settings) is False


def test_write_preserves_other_keys(tmp_path: Path) -> None:
    """他キーを含む app_config.json でも low_memory_mode 更新で他キーを壊さない。"""
    settings = Settings(data_dir=tmp_path)
    settings.app_config_file.parent.mkdir(parents=True, exist_ok=True)
    settings.app_config_file.write_text(json.dumps({"other": "keep"}), encoding="utf-8")

    write_low_memory_mode(settings, True)

    data = json.loads(settings.app_config_file.read_text(encoding="utf-8"))
    assert data["other"] == "keep"
    assert data["low_memory_mode"] is True


def test_corrupt_file_falls_back_to_false(tmp_path: Path) -> None:
    """不正なJSONでも例外を投げず False を返す(安全側)。"""
    settings = Settings(data_dir=tmp_path)
    settings.app_config_file.parent.mkdir(parents=True, exist_ok=True)
    settings.app_config_file.write_text("{ broken", encoding="utf-8")
    assert read_low_memory_mode(settings) is False
