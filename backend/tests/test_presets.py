"""プリセット保存・一覧・削除の単体テスト。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ics_backend.config import Settings
from ics_backend.errors import InputValidationError
from ics_backend.presets import PresetStore


def test_save_list_delete(tmp_path: Path) -> None:
    """保存→一覧→削除が一貫して動作すること。"""
    store = PresetStore(Settings(data_dir=tmp_path))
    assert store.list_presets() == []

    saved = store.save(
        name="マイキャラ",
        kind="text2img",
        params={"prompt": "1girl", "seed": 12345, "checkpoint": "model.safetensors"},
        created_at=1000.0,
        preset_id="abc123",
    )
    assert saved.id == "abc123"

    listed = store.list_presets()
    assert len(listed) == 1
    assert listed[0].params["seed"] == 12345

    assert store.delete("abc123") is True
    assert store.list_presets() == []
    assert store.delete("abc123") is False


def test_list_sorted_newest_first(tmp_path: Path) -> None:
    """一覧は作成時刻の新しい順で返ること。"""
    store = PresetStore(Settings(data_dir=tmp_path))
    store.save("古い", "text2img", {}, created_at=1.0, preset_id="old")
    store.save("新しい", "text2img", {}, created_at=2.0, preset_id="new")
    listed = store.list_presets()
    assert [p.id for p in listed] == ["new", "old"]


# クライアント由来IDをパスへ連結するため、_path はパストラバーサルや不正文字を拒否する。
# 以下は save()/delete() の双方で InputValidationError となるべき不正IDの一覧。
_INVALID_IDS = ["../evil", "a/b", "a.b", "", " "]


@pytest.mark.parametrize("bad_id", _INVALID_IDS)
def test_save_rejects_invalid_id(tmp_path: Path, bad_id: str) -> None:
    """不正なプリセットID(パストラバーサル・区切り文字・空・空白)は save() で拒否される。"""
    store = PresetStore(Settings(data_dir=tmp_path))
    with pytest.raises(InputValidationError):
        store.save("名前", "text2img", {}, created_at=1.0, preset_id=bad_id)


@pytest.mark.parametrize("bad_id", _INVALID_IDS)
def test_delete_rejects_invalid_id(tmp_path: Path, bad_id: str) -> None:
    """不正なプリセットIDは delete() でも同様に拒否される。"""
    store = PresetStore(Settings(data_dir=tmp_path))
    with pytest.raises(InputValidationError):
        store.delete(bad_id)


def test_valid_id_accepted(tmp_path: Path) -> None:
    """英数・アンダースコア・ハイフンのみからなる正当なIDは受理される。"""
    store = PresetStore(Settings(data_dir=tmp_path))
    saved = store.save(
        "正当", "text2img", {"prompt": "1girl"}, created_at=1.0, preset_id="abc-123_XYZ"
    )
    assert saved.id == "abc-123_XYZ"
    assert [p.id for p in store.list_presets()] == ["abc-123_XYZ"]
    assert store.delete("abc-123_XYZ") is True


def test_save_is_atomic_no_tmp_left(tmp_path: Path) -> None:
    """save() 成功後に一時ファイル(<id>.json.tmp)が残らない(os.replace で原子的に確定)。"""
    settings = Settings(data_dir=tmp_path)
    store = PresetStore(settings)
    store.save("原子性", "text2img", {"seed": 1}, created_at=1.0, preset_id="atomic1")

    presets_dir = settings.presets_dir
    # 確定後の本体JSONは存在し、途中書き込み用の .tmp は残っていないこと。
    assert (presets_dir / "atomic1.json").exists()
    assert not (presets_dir / "atomic1.json.tmp").exists()
    assert list(presets_dir.glob("*.tmp")) == []


def test_save_overwrite_same_id_is_readable(tmp_path: Path) -> None:
    """同一IDへの上書き保存が読み取れる(直近の内容へ置き換わる)。"""
    settings = Settings(data_dir=tmp_path)
    store = PresetStore(settings)
    store.save("旧", "text2img", {"prompt": "old"}, created_at=1.0, preset_id="dup")
    store.save("新", "img2img", {"prompt": "new"}, created_at=2.0, preset_id="dup")

    listed = store.list_presets()
    # 同一IDのため件数は1件のまま、内容は上書き後(新)を反映する。
    assert len(listed) == 1
    updated = listed[0]
    assert updated.id == "dup"
    assert updated.name == "新"
    assert updated.kind == "img2img"
    assert updated.params == {"prompt": "new"}
    assert updated.created_at == 2.0
    # 上書き後も一時ファイルは残らないこと。
    assert list(settings.presets_dir.glob("*.tmp")) == []


def test_save_keeps_body_and_cleans_tmp_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """os.replace 失敗時: 既存の本体JSONは無傷のまま、書込済みの .tmp が残らない(原子性+後始末)。

    非原子な直接 write_text へ戻すと本体が0バイト/途中JSONに破損し、また失敗時の後始末が無いと
    .tmp が残る。本テストは tmp→os.replace 化と replace 失敗時クリーンアップ双方の回帰検出になる。
    """
    settings = Settings(data_dir=tmp_path)
    store = PresetStore(settings)
    store.save("旧", "text2img", {"prompt": "old"}, created_at=1.0, preset_id="dup")

    def boom(src: object, dst: object) -> None:
        raise OSError("擬似的な replace 失敗(読み手がロック中 等)")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.save("新", "img2img", {"prompt": "new"}, created_at=2.0, preset_id="dup")

    presets_dir = settings.presets_dir
    # 失敗時に書込済み .tmp が後始末され残らないこと。
    assert list(presets_dir.glob("*.tmp")) == []
    # 本体JSONは旧内容のまま読める(書込途中の破損が観測されない=原子性)。
    listed = store.list_presets()
    assert len(listed) == 1
    assert listed[0].name == "旧"
    assert listed[0].params == {"prompt": "old"}
