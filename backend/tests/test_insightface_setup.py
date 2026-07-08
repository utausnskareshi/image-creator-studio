"""InsightFace antelopev2 配置(ensure_insightface_models)の単体テスト。

ComfyUI 標準 models 配下への複製と、自動DLが残す壊れた二重ネスト/zip の自己修復を検証する。
"""

from __future__ import annotations

from pathlib import Path

from ics_backend.config import Settings
from ics_backend.insightface_setup import ensure_insightface_models


def _make_src_onnx(settings: Settings) -> Path:
    """data_dir 側に擬似 antelopev2 onnx(5個)を作成し、その src ディレクトリを返す。"""
    src = settings.models_dir / "insightface" / "models" / "antelopev2"
    src.mkdir(parents=True, exist_ok=True)
    for name in (
        "1k3d68.onnx",
        "2d106det.onnx",
        "genderage.onnx",
        "glintr100.onnx",
        "scrfd_10g_bnkps.onnx",
    ):
        (src / name).write_bytes(b"onnx-" + name.encode())
    return src


def test_copies_onnx_to_comfyui_models(tmp_path: Path) -> None:
    """導入済み onnx が ComfyUI 標準 models/insightface/models/antelopev2 へ複製される。"""
    settings = Settings(data_dir=tmp_path)
    _make_src_onnx(settings)

    ensure_insightface_models(settings)

    dst = settings.comfyui_dir / "models" / "insightface" / "models" / "antelopev2"
    copied = sorted(p.name for p in dst.glob("*.onnx"))
    assert copied == [
        "1k3d68.onnx",
        "2d106det.onnx",
        "genderage.onnx",
        "glintr100.onnx",
        "scrfd_10g_bnkps.onnx",
    ]


def test_self_heals_broken_autodownload(tmp_path: Path) -> None:
    """自動DLが残す二重ネスト(antelopev2/antelopev2)と antelopev2.zip を除去する。"""
    settings = Settings(data_dir=tmp_path)
    _make_src_onnx(settings)
    dst = settings.comfyui_dir / "models" / "insightface" / "models" / "antelopev2"
    dst.mkdir(parents=True, exist_ok=True)
    # 壊れた二重ネストと zip を用意する。
    (dst / "antelopev2").mkdir()
    (dst / "antelopev2" / "junk.onnx").write_bytes(b"junk")
    (dst.parent / "antelopev2.zip").write_bytes(b"zip")

    ensure_insightface_models(settings)

    assert not (dst / "antelopev2").exists()
    assert not (dst.parent / "antelopev2.zip").exists()
    assert (dst / "scrfd_10g_bnkps.onnx").exists()


def test_noop_when_not_installed(tmp_path: Path) -> None:
    """未導入(src に onnx 無し)なら何もせず、ComfyUI 側 dst も作らない。"""
    settings = Settings(data_dir=tmp_path)

    ensure_insightface_models(settings)

    dst = settings.comfyui_dir / "models" / "insightface" / "models" / "antelopev2"
    assert not dst.exists()
