"""パラパラ動画(flipbook)の ffmpeg 引数組み立て・検証のテスト(ffmpeg実体には依存しない)。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ics_backend import flipbook
from ics_backend.api.files import _MEDIA_TYPES, _kind_for
from ics_backend.api.generate import _guess_media_type
from ics_backend.config import Settings
from ics_backend.flipbook import FlipbookAssembleIn, FrameRef


def test_media_type_for_animation_outputs() -> None:
    """出力(GIF/APNG/MP4)が <img>/<video> で表示できるMIMEで配信される(APNGがoctet-streamにならない)。"""
    assert _guess_media_type("ICS_flipbook_ab.gif") == "image/gif"
    assert _guess_media_type("ICS_flipbook_ab.apng") == "image/apng"
    assert _guess_media_type("ICS_flipbook_ab.mp4") == "video/mp4"


def test_files_recognizes_apng_output() -> None:
    """パラパラ動画のAPNG出力が『ファイル』画面の一覧・配信対象(image / image/apng)になる。"""
    assert _kind_for("ICS_flipbook_ab.apng") == "image"
    assert _kind_for("ICS_flipbook_ab.gif") == "image"
    assert _kind_for("ICS_flipbook_ab.mp4") == "video"
    assert _MEDIA_TYPES[".apng"] == "image/apng"


def test_assemble_in_validation() -> None:
    # 正常
    FlipbookAssembleIn(
        frames=[FrameRef(filename="grid.png")], mode="grid", rows=2, cols=2, output_format="gif"
    )
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(frames=[FrameRef(filename="g.png")], mode="bogus")
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(frames=[FrameRef(filename="g.png")], output_format="avi")
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(frames=[], mode="grid")
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(frames=[FrameRef(filename="a.png")], mode="batch")  # 2コマ未満


def test_grid_requires_two_or_more_cells() -> None:
    """gridモードで rows=1,cols=1(=1コマ)は静止画となり無意味なため ValidationError で拒否される。"""
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(
            frames=[FrameRef(filename="grid.png")], mode="grid", rows=1, cols=1
        )


def test_grid_rejects_multiple_frames() -> None:
    """gridモードはグリッド画像1枚を分割する仕様のため、2枚以上の frames は ValidationError で拒否される。"""
    with pytest.raises(ValidationError):
        FlipbookAssembleIn(
            frames=[FrameRef(filename="g1.png"), FrameRef(filename="g2.png")],
            mode="grid",
            rows=2,
            cols=2,
        )


def test_grid_single_frame_two_by_two_builds() -> None:
    """gridモードで frames=1枚・rows=2・cols=2(=4コマ>=2)は正常に構築できる。"""
    params = FlipbookAssembleIn(
        frames=[FrameRef(filename="grid.png")], mode="grid", rows=2, cols=2
    )
    assert params.mode == "grid"
    assert params.rows == 2
    assert params.cols == 2
    assert len(params.frames) == 1


def test_safe_output_path_rejects_parent_traversal(tmp_path: Path) -> None:
    """subfolder に '..' を含むパストラバーサルは outputs_dir 外へ出るため FlipbookError で拒否される。"""
    settings = Settings(data_dir=tmp_path)
    ref = flipbook.FrameRef(filename="evil.png", subfolder="..")
    with pytest.raises(flipbook.FlipbookError):
        flipbook._safe_output_path(settings, ref)


def test_safe_output_path_rejects_absolute_filename(tmp_path: Path) -> None:
    """filename に絶対パスを与えると outputs_dir 外を指すため FlipbookError で拒否される。"""
    settings = Settings(data_dir=tmp_path)
    # 絶対パス(Windows: C:\..., POSIX: /...)は base を無視して解決されるため範囲外となる。
    absolute = str((tmp_path.parent / "outside" / "abs.png").resolve())
    ref = flipbook.FrameRef(filename=absolute)
    with pytest.raises(flipbook.FlipbookError):
        flipbook._safe_output_path(settings, ref)


def test_safe_output_path_rejects_missing_file(tmp_path: Path) -> None:
    """outputs_dir 配下の正当なパスでも実ファイルが存在しなければ FlipbookError で拒否される。"""
    settings = Settings(data_dir=tmp_path)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    ref = flipbook.FrameRef(filename="not_there.png")
    with pytest.raises(flipbook.FlipbookError):
        flipbook._safe_output_path(settings, ref)


def test_play_order() -> None:
    assert flipbook._play_order(4, False) == [0, 1, 2, 3]
    assert flipbook._play_order(4, True) == [0, 1, 2, 3, 2, 1]
    assert flipbook._play_order(2, True) == [0, 1]  # n<=2 は折り返さない


def test_encode_args_gif() -> None:
    args = flipbook._encode_args(Path("ffmpeg.exe"), "seq/f_%04d.png", 8, "gif", Path("out.gif"))
    s = " ".join(args)
    # 入力側 framerate で各コマ 1/fps 秒を確保(concat方式の2フレーム潰れ対策)。
    assert "-framerate 8" in s
    assert "seq/f_%04d.png" in s
    assert "palettegen" in s and "paletteuse" in s
    assert "-loop 0" in s
    # 出力 -r は付けない(入力framerateで尺が決まるため)。
    assert "-r 8" not in s


def test_encode_args_mp4_even_scale() -> None:
    args = flipbook._encode_args(Path("ffmpeg.exe"), "seq/f_%04d.png", 10, "mp4", Path("o.mp4"))
    s = " ".join(args)
    assert "-framerate 10" in s
    assert "libx264" in s and "yuv420p" in s
    assert "scale=trunc(iw/2)*2:trunc(ih/2)*2" in s


def test_encode_args_apng() -> None:
    args = flipbook._encode_args(Path("ffmpeg.exe"), "seq/f_%04d.png", 6, "apng", Path("o.apng"))
    s = " ".join(args)
    assert "-framerate 6" in s
    assert "-f apng" in s
    assert "-plays 0" in s


def test_ffmpeg_exe_detection(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert flipbook.ffmpeg_exe(settings) is None
    exe = settings.models_dir / "ffmpeg" / "ffmpeg-7.1-essentials_build" / "bin" / "ffmpeg.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"x")
    found = flipbook.ffmpeg_exe(settings)
    assert found is not None and found.name == "ffmpeg.exe"
