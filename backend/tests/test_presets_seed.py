"""既定プリセットの初回投入(presets_seed)のテスト。

同梱カタログの妥当性と、初回のみ投入・ユーザー削除の尊重(再投入しない)を検証する。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ics_backend.config import Settings
from ics_backend.limits import FLIPBOOK_MAX_FRAMES, FLIPBOOK_MIN_FRAMES
from ics_backend.presets import Preset, PresetStore
from ics_backend.presets_seed import load_default_catalog, seed_default_presets

# フロントの各画面が PresetBar に渡す kind と一致していること。
EXPECTED_KINDS = {"text2img", "img2img", "pose", "face", "inpaint", "i2v", "flipbook"}


def _expected_count(kind: str) -> int:
    """既定プリセットの想定件数(text2img は100件へ拡張、他は30件)。"""
    return 100 if kind == "text2img" else 30


EXPECTED_TOTAL = sum(_expected_count(k) for k in EXPECTED_KINDS)  # 100 + 30*6 = 280


def test_catalog_has_all_kinds_expected_counts() -> None:
    """同梱カタログは7画面ぶんを持ち(text2img=100, 他=30)、seed は常に null。"""
    catalog = load_default_catalog()
    assert set(catalog.keys()) == EXPECTED_KINDS
    for kind in EXPECTED_KINDS:
        items = catalog[kind]
        assert len(items) == _expected_count(kind), kind
        for item in items:
            name = item["name"]
            params = item["params"]
            assert isinstance(name, str) and name
            assert isinstance(params, dict)
            # 生成のたびにランダムにするため seed は null 固定。
            assert params.get("seed") is None
            # flipbook の frames は AnimateLCM 学習長(FLIPBOOK_MAX_FRAMES=16)以内であること
            # (学習長超のフレームはモーションが劣化するため、カタログ側で上限を守る)。
            if kind == "flipbook":
                frames = params.get("frames")
                assert isinstance(frames, int), (name, frames)
                assert FLIPBOOK_MIN_FRAMES <= frames <= FLIPBOOK_MAX_FRAMES, (name, frames)


def test_seed_creates_all_presets(tmp_path: Path) -> None:
    """初回投入で全 kind の全件が作成され、ID は一意。"""
    settings = Settings(data_dir=tmp_path)
    count = seed_default_presets(settings)
    assert count == EXPECTED_TOTAL

    presets = PresetStore(settings).list_presets()
    assert len(presets) == EXPECTED_TOTAL
    by_kind: dict[str, int] = {}
    for preset in presets:
        by_kind[preset.kind] = by_kind.get(preset.kind, 0) + 1
    assert by_kind == {kind: _expected_count(kind) for kind in EXPECTED_KINDS}
    assert len({preset.id for preset in presets}) == EXPECTED_TOTAL


def test_seed_is_idempotent(tmp_path: Path) -> None:
    """二度目の投入はマーカーで抑止され、何も起きない。"""
    settings = Settings(data_dir=tmp_path)
    assert seed_default_presets(settings) == EXPECTED_TOTAL
    assert seed_default_presets(settings) == 0
    assert len(PresetStore(settings).list_presets()) == EXPECTED_TOTAL


def test_seed_respects_user_deletion(tmp_path: Path) -> None:
    """ユーザーが削除した既定プリセットは再起動(再実行)で復活しない。"""
    settings = Settings(data_dir=tmp_path)
    seed_default_presets(settings)
    store = PresetStore(settings)
    target = store.list_presets()[0]
    assert store.delete(target.id) is True

    assert seed_default_presets(settings) == 0  # マーカー存在のため再投入しない
    remaining = store.list_presets()
    assert len(remaining) == EXPECTED_TOTAL - 1
    assert all(preset.id != target.id for preset in remaining)


def test_seed_reseeds_on_version_bump(tmp_path: Path) -> None:
    """既定バージョンが上がると(古いマーカーがあると)既定プリセットを再シード(更新)する。"""
    settings = Settings(data_dir=tmp_path)
    assert seed_default_presets(settings) == EXPECTED_TOTAL
    # マーカーを旧バージョン(v1相当)へ巻き戻すと、再シードで default-* が更新される。
    marker = settings.presets_dir / ".defaults_seeded"
    marker.write_text("1\n", encoding="utf-8")
    assert seed_default_presets(settings) == EXPECTED_TOTAL
    assert len(PresetStore(settings).list_presets()) == EXPECTED_TOTAL
    # 最新版を投入済みのため、次は再投入しない。
    assert seed_default_presets(settings) == 0


def test_seeded_kind_order_follows_catalog(tmp_path: Path) -> None:
    """各 kind 内で、カタログ先頭の要素が一覧の先頭(最新)に来る。"""
    settings = Settings(data_dir=tmp_path)
    seed_default_presets(settings)
    catalog = load_default_catalog()
    presets = PresetStore(settings).list_presets()  # created_at 降順

    for kind in EXPECTED_KINDS:
        in_kind = [preset for preset in presets if preset.kind == kind]
        assert in_kind[0].name == catalog[kind][0]["name"], kind


def test_seed_restores_marker_on_midway_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """投入ループ途中で OSError が起きると、新規環境ではマーカーが消え次回再投入できる。

    新規環境(初回投入)では is_update が False のため、途中失敗時に実装は
    マーカー(.defaults_seeded)を削除する。これにより次回起動で全件を再投入できる。
    monkeypatch で PresetStore.save をN回目に OSError を送出するよう差し替え、
    失敗の伝播とマーカー消滅を確認する。save を元へ戻して再実行すると全件投入される。
    """
    settings = Settings(data_dir=tmp_path)
    marker = settings.presets_dir / ".defaults_seeded"

    # 元の save を保持しつつ、N回目の呼び出しで OSError を送出するラッパへ差し替える。
    original_save = PresetStore.save
    fail_at = 5  # ループ途中(先頭 kind の内部)で失敗させる
    calls = {"n": 0}

    def flaky_save(
        self: PresetStore,
        name: str,
        kind: str,
        params: dict[str, object],
        created_at: float,
        preset_id: str,
    ) -> Preset:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise OSError("擬似的なディスク書込エラー")
        return original_save(self, name, kind, params, created_at, preset_id)

    monkeypatch.setattr(PresetStore, "save", flaky_save)

    # 途中失敗は OSError として呼び出し元へ伝播する。
    with pytest.raises(OSError):
        seed_default_presets(settings)

    # 新規環境では失敗時にマーカーを削除するため、消えていること(=次回再投入可能)。
    assert not marker.exists()

    # save を元の実装へ戻し、再実行すると全件が投入される。
    monkeypatch.setattr(PresetStore, "save", original_save)
    assert seed_default_presets(settings) == EXPECTED_TOTAL
    assert len(PresetStore(settings).list_presets()) == EXPECTED_TOTAL
    assert marker.exists()
