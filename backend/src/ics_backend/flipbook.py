"""パラパラ動画(コマ割りアニメ)の組み立て。

複数のコマ画像(batch: 生成された連続フレーム / grid: 1枚のグリッド画像を分割)を、
ffmpeg の image2 連番デマクサ(`-framerate F -i f_%04d.png`)で読み込み、GIF / APNG / MP4 を
出力する。ffmpeg は data_dir/models/ffmpeg 配下に配置済みのもの(モデル管理でDL)を使う。

重要: 静止画(PNG)を `-i` で個別入力し concat フィルタで繋ぐ方式は、各入力の尺がほぼゼロのため
出力時に2フレーム程度へ潰れる(実機で確認)。そのため、再生順に連番化したPNG列を image2 デマクサへ
渡す方式を採る(これだとフレーム数どおりに連結される)。
"""

from __future__ import annotations

import logging
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, model_validator

from .config import Settings
from .util.imagesize import read_image_size

logger = logging.getLogger(__name__)

_EXT = {"gif": "gif", "apng": "apng", "mp4": "mp4"}
_MODES = {"grid", "batch"}
# 起動時の一時ディレクトリ掃除で「これより新しいものは消さない」年齢しきい値(秒)。
# 進行中の assemble(通常は数秒〜数十秒)を、別プロセスの起動時掃除が巻き込んで壊さないための安全弁。
_STALE_WORKDIR_MIN_AGE_SEC = 3600
# Windowsでコンソールウィンドウを出さないフラグ(CREATE_NO_WINDOW)。
_CREATE_NO_WINDOW = 0x0800_0000


class FlipbookError(RuntimeError):
    """パラパラ動画の組み立てが行えない/失敗したことを表す。"""


class FrameRef(BaseModel):
    """生成コマ画像の参照(ComfyUI出力 = outputs_dir 配下)。"""

    filename: str
    subfolder: str = ""
    type: str = "output"


class FlipbookAssembleIn(BaseModel):
    """組み立てリクエスト。batch は frames=[コマ画像N枚]、grid は frames=[グリッド画像1枚]。"""

    frames: list[FrameRef]
    mode: str = "batch"  # batch(複数枚) / grid(1枚を分割)
    rows: int = Field(default=2, ge=1, le=4)  # gridの行数
    cols: int = Field(default=2, ge=1, le=4)  # gridの列数
    fps: int = Field(default=8, ge=1, le=30)
    output_format: str = "gif"  # gif / apng / mp4
    pingpong: bool = False  # 往復ループ

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.mode not in _MODES:
            raise ValueError(f"未対応のモードです: {self.mode}")
        if self.output_format not in _EXT:
            raise ValueError(f"未対応の出力形式です: {self.output_format}")
        if not self.frames:
            raise ValueError("コマ画像がありません。")
        if self.mode == "batch" and len(self.frames) < 2:
            raise ValueError("バッチモードは2コマ以上が必要です。")
        if self.mode == "grid":
            # grid はグリッド画像1枚を分割する。複数枚は 2枚目以降が黙って捨てられるため拒否する。
            if len(self.frames) != 1:
                raise ValueError("グリッドモードはグリッド画像を1枚だけ指定してください。")
            # rows×cols=1 では1コマの静止画になり「パラパラ動画」として無意味なため拒否する。
            if self.rows * self.cols < 2:
                raise ValueError("グリッドは合計2コマ以上(rows×cols>=2)が必要です。")
        return self


def cleanup_stale_workdirs(settings: Settings) -> None:
    """前回プロセスの異常終了で残った連結用一時ディレクトリ(ics_flip_*)を削除する。

    一時領域は data_dir/cache 配下のためアンインストールでは消えるが、クラッシュ/強制終了の
    たびにコマ画像のコピー(1回あたり数十MBになりうる)が蓄積し、ディスク使用量表示にも
    現れない。起動時に前回分を掃除する。

    ただし十分に古い(_STALE_WORKDIR_MIN_AGE_SEC 超)ものだけを対象にする。アプリの二重起動や
    同一 data_dir を共有する開発用 backend が起動すると、その lifespan 起動時の掃除が「別プロセスで
    実行中の assemble」の作業ディレクトリを消し、進行中の組み立てを壊しうるため、年齢で選別して
    進行中(直近作成)のものには触れない。判定不能(stat 失敗)なものは安全側で残す。
    """
    if not settings.cache_dir.is_dir():
        return
    now = time.time()
    for stale in settings.cache_dir.glob("ics_flip_*"):
        if not stale.is_dir():
            continue
        try:
            age = now - stale.stat().st_mtime
        except OSError:
            continue
        if age > _STALE_WORKDIR_MIN_AGE_SEC:
            shutil.rmtree(stale, ignore_errors=True)


def ffmpeg_exe(settings: Settings) -> Path | None:
    """配置済み ffmpeg.exe を探して返す(無ければ None)。"""
    base = settings.models_dir / "ffmpeg"
    if not base.exists():
        return None
    for candidate in base.rglob("ffmpeg.exe"):
        return candidate
    return None


def _safe_output_path(settings: Settings, ref: FrameRef) -> Path:
    """frame 参照を outputs_dir 配下の安全な絶対パスへ解決する(パストラバーサル対策)。"""
    base = settings.outputs_dir.resolve()
    target = (base / ref.subfolder / ref.filename).resolve()
    if target != base and base not in target.parents:
        raise FlipbookError("不正なコマ画像パスです。")
    if not target.is_file():
        raise FlipbookError(f"コマ画像が見つかりません: {ref.filename}")
    return target


def _play_order(n: int, pingpong: bool) -> list[int]:
    """コマの再生順。pingpong なら端を除いて折り返す(0,1,2,1 のように)。"""
    order = list(range(n))
    if pingpong and n > 2:
        order += list(range(n - 2, 0, -1))
    return order


def _run_ffmpeg(args: list[str]) -> None:
    """ffmpeg を実行する(失敗は stderr 末尾付きで FlipbookError)。"""
    logger.info("ffmpeg実行: %s", " ".join(args))
    creationflags = _CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.run(args, capture_output=True, creationflags=creationflags, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", errors="replace").strip()[-600:]
        raise FlipbookError(f"FFmpegの実行に失敗しました(code={proc.returncode}): {tail}")


def _encode_args(ffmpeg: Path, seq_pattern: str, fps: int, fmt: str, out: Path) -> list[str]:
    """連番PNG(seq_pattern=.../f_%04d.png)を image2 デマクサで読み、形式別にエンコードする argv。

    入力側に `-framerate` を与えることで、各コマがちょうど 1/fps 秒となり、コマ数どおりに連結される。
    """
    args = [str(ffmpeg), "-y", "-framerate", str(fps), "-i", seq_pattern]
    if fmt == "gif":
        # パレット生成で高品質なGIFにする。
        args += [
            "-filter_complex",
            "[0:v]split[gv][gp];[gp]palettegen=stats_mode=diff[pal];"
            "[gv][pal]paletteuse=dither=bayer:bayer_scale=3[out]",
            "-map",
            "[out]",
            "-loop",
            "0",
        ]
    elif fmt == "apng":
        args += ["-f", "apng", "-plays", "0"]
    else:  # mp4 (h264 は偶数解像度が必要なため偶数へ丸める)
        args += [
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    args.append(str(out))
    return args


def _extract_grid_cells(
    ffmpeg: Path, grid: Path, width: int, height: int, rows: int, cols: int, dest_dir: Path
) -> list[Path]:
    """グリッド画像を rows×cols のセル画像へ切り出し、行優先の順でファイルパスを返す。"""
    cell_w, cell_h = width // cols, height // rows
    cells: list[Path] = []
    index = 0
    for r in range(rows):
        for c in range(cols):
            cell = dest_dir / f"cell_{index:04d}.png"
            _run_ffmpeg(
                [
                    str(ffmpeg),
                    "-y",
                    "-i",
                    str(grid),
                    "-vf",
                    f"crop={cell_w}:{cell_h}:{c * cell_w}:{r * cell_h}",
                    str(cell),
                ]
            )
            cells.append(cell)
            index += 1
    return cells


def assemble(settings: Settings, params: FlipbookAssembleIn) -> dict[str, str]:
    """生成済みコマからアニメを組み立て、出力メディアの参照(ファイル名・種別)を返す。

    再生順(往復含む)に連番化したPNG列を image2 デマクサへ渡してエンコードする。

    Raises:
        FlipbookError: ffmpeg 未導入・コマ画像不正・実行失敗の場合。
    """
    exe = ffmpeg_exe(settings)
    if exe is None:
        raise FlipbookError("FFmpeg が未導入です。モデル管理でダウンロードしてください。")

    paths = [_safe_output_path(settings, frame) for frame in params.frames]
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    # 一時領域は data_dir 配下(cache_dir)に作る。中身はユーザー生成画像のコピー(連番PNG/gridセル)で、
    # %TEMP% に置くとクラッシュ/強制終了時に data_dir 外へ残留し、完全アンインストール要件に反する。
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"ICS_flipbook_{secrets.token_hex(8)}.{_EXT[params.output_format]}"
    out_path = settings.outputs_dir / out_name

    with tempfile.TemporaryDirectory(prefix="ics_flip_", dir=str(settings.cache_dir)) as tmp:
        work = Path(tmp)
        if params.mode == "grid":
            size = read_image_size(paths[0].read_bytes())
            if size is None:
                raise FlipbookError("グリッド画像のサイズを判定できませんでした。")
            width, height = size
            if width < params.cols or height < params.rows:
                raise FlipbookError("グリッド分割に対して画像が小さすぎます。")
            source_frames = _extract_grid_cells(
                exe, paths[0], width, height, params.rows, params.cols, work
            )
        else:
            source_frames = paths

        # 再生順に連番(f_0000.png ...)へコピーし、image2 デマクサで読めるようにする。
        seq_dir = work / "seq"
        seq_dir.mkdir()
        for position, index in enumerate(_play_order(len(source_frames), params.pingpong)):
            shutil.copyfile(source_frames[index], seq_dir / f"f_{position:04d}.png")

        # ffmpeg は一時領域へ出力し、成功時のみ outputs_dir へ移動する。エンコード途中失敗
        # (壊れたコマ・ディスクフル等)の部分ファイルを outputs_dir(=ファイル画面)へ残さない。
        tmp_out = work / out_name
        args = _encode_args(
            exe, (seq_dir / "f_%04d.png").as_posix(), params.fps, params.output_format, tmp_out
        )
        _run_ffmpeg(args)
        if not tmp_out.is_file():
            raise FlipbookError("出力ファイルが生成されませんでした。")
        shutil.move(str(tmp_out), str(out_path))

    kind = "video" if params.output_format == "mp4" else "image"
    return {"filename": out_name, "subfolder": "", "type": "output", "kind": kind}
