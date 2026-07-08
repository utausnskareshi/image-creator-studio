"""モデルが扱える入力範囲の定義とバリデーション。

各モデルの公式仕様・実機(VRAM8GB)で通る値を上限とする。
「安全マージンで過度に絞る」ことはせず、技術的に必須の条件(解像度の倍数・Wanのフレーム数則)
のみを検証する。上限を変えたい場合はこのモジュールの定数だけを調整すればよい。
"""

from __future__ import annotations

# ===== 画像(SDXL / FLUX 系) =====
# SDXL/FLUX が扱える解像度範囲。高解像はタイルVAE/低VRAMモードと併用して生成する。
IMAGE_MIN_DIM = 256
IMAGE_MAX_DIM = 2048
# 同時生成枚数。大解像度×大batchは実機性能・VRAMに依存する。
IMAGE_MAX_BATCH = 4
# 解像度はこの倍数であること(SDXL/FLUX の潜在空間は画素の1/8。技術的必須条件)。
DIM_MULTIPLE = 8

# ===== 共通(サンプリング) =====
MAX_SEED = 2**32 - 1
MAX_STEPS = 150
MAX_STEPS_VIDEO = 60
MIN_CFG = 1.0
MAX_CFG = 20.0

# ===== 動画(Wan2.2 TI2V-5B) =====
# 公式仕様: 720p(1280×704)・24fps・5秒(121フレーム)。8GBでも fp8+オフロードで動作する。
VIDEO_MIN_DIM = 256
VIDEO_MAX_DIM = 1280
VIDEO_MIN_LENGTH = 9
VIDEO_MAX_LENGTH = 121
# Wan系はフレーム数が 4n+1 である必要がある(技術的必須条件)。
VIDEO_LENGTH_BASE = 4
VIDEO_MAX_FPS = 60
# 総量上限(width×height×length)。各軸上限(1280/1280/121)は独立に許可されるため、その最大組合せ
# (1280×1280×121)は公式ベースライン(1280×704×121=720p/5秒)の約1.8倍のラテント体積になり、
# 8GBでは fp8+オフロードでも OOM する。8GBで動作実証済みのベースライン体積を総量上限とし、これを
# 超える構成は入力段で弾いて実行時OOM(原因が伝わらない失敗)を防ぐ。
VIDEO_MAX_VOLUME = 1280 * 704 * 121

# ===== パラパラ動画(AnimateDiff + AnimateLCM・SD1.5) =====
# AnimateLCM のモーションモジュールは16フレーム学習(スイートスポット)。コンテキスト窓を使わず一括
# 生成するため、学習長を超える17コマ以上はモーションが劣化する。品質確保のため上限を16に合わせる
# (往復ループ pingpong で実効30コマ相当まで伸ばせる)。解像度は SD1.5 基準の512×512固定。
FLIPBOOK_MIN_FRAMES = 8
FLIPBOOK_MAX_FRAMES = 16
FLIPBOOK_DEFAULT_FRAMES = 16
FLIPBOOK_DIM = 512

# ===== 入力画像(inpaint / upscale / 背景除去の元画像) =====
# 実機で扱える範囲(2048×2048)。これらは入力寸法がそのまま生成/処理解像度を駆動する
# (inpaint=入力解像度で再生成・upscale=入力×4を出力・removebg=フル解像度で合成)ため、
# これを超える巨大入力のみ拒否する。
INPUT_MAX_PIXELS = 4_194_304

# ===== 入力画像(img2img / ポーズ / 顔 / 動画の元画像: デコード保護) =====
# これらのワークフローは入力を内部で縮小する(img2img=1MPへ縮小・pose=DWPose 512・
# face=顔検出時に縮小・i2v=指定width/heightへ縮小)ため、入力寸法は生成解像度を駆動しない。
# スマホ/デジカメ写真(12〜48MP)を通しつつ、高圧縮の病的な巨大画像のフル解像度デコードに
# よる RAM 枯渇のみを防ぐ上限(8192×8192)とする。
INPUT_DECODE_MAX_PIXELS = 67_108_864


def validate_image_resolution(width: int, height: int) -> None:
    """画像の解像度が技術的必須条件(8の倍数)を満たすか検証する。

    各辺の最小/最大は Field 側(ge/le)で担保する。ここでは倍数のみを見る。

    Raises:
        ValueError: 8の倍数でない場合。
    """
    if width % DIM_MULTIPLE != 0 or height % DIM_MULTIPLE != 0:
        raise ValueError(f"幅・高さは{DIM_MULTIPLE}の倍数で指定してください")


def validate_video_resolution(width: int, height: int, length: int) -> None:
    """動画の解像度・フレーム数が技術的必須条件を満たすか検証する。

    各辺・フレーム数の範囲は Field 側で担保する。ここでは倍数と Wan の 4n+1 則を見る。

    Raises:
        ValueError: 8の倍数でない、またはフレーム数が 4n+1 でない場合。
    """
    if width % DIM_MULTIPLE != 0 or height % DIM_MULTIPLE != 0:
        raise ValueError(f"幅・高さは{DIM_MULTIPLE}の倍数で指定してください")
    if (length - 1) % VIDEO_LENGTH_BASE != 0:
        raise ValueError("フレーム数は 4n+1(例: 49, 81, 121)で指定してください")
    if width * height * length > VIDEO_MAX_VOLUME:
        raise ValueError(
            "解像度×フレーム数の合計が大きすぎます(8GB上限)。解像度かフレーム数を下げてください"
        )
