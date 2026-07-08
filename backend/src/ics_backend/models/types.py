"""モデル定義の型。

1モデルは複数ファイル(本体・VAE・テキストエンコーダ等)から構成されうるため、
ModelEntry が複数の ModelFile を持つ構造とする。配置先はすべて data_dir/models 配下で、
ComfyUI の標準ディレクトリ構成(checkpoints/loras/vae/...)に対応する dest_subdir を持つ。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel


class ModelType(StrEnum):
    """モデル種別(ComfyUIのディレクトリ区分に概ね対応)。"""

    checkpoint = "checkpoint"
    diffusion_model = "diffusion_model"  # GGUF/単体UNet等
    lora = "lora"
    controlnet = "controlnet"
    vae = "vae"
    text_encoder = "text_encoder"
    clip_vision = "clip_vision"
    upscale_model = "upscale_model"
    insightface = "insightface"  # 顔解析(InstantID/PuLID等)
    ipadapter = "ipadapter"
    video = "video"  # I2Vモデル
    rembg = "rembg"  # 背景除去(rembg/u2net)。ComfyUIのモデルフォルダではなくU2NET_HOMEから読まれる
    controlnet_aux = "controlnet_aux"  # 前処理器の二次モデル(DWPose等)。AUX_ANNOTATOR_CKPTS_PATHから読まれる
    prompt_llm = "prompt_llm"  # プロンプト生成用ローカルLLM(GGUF)。ComfyUIではなくバックエンドがCPUで使う
    tool = "tool"  # 補助ツール(ffmpeg等)。生成には使わず、バックエンドの後処理(パラパラ動画出力)で使う
    motion_module = "motion_module"  # AnimateDiff/AnimateLCM のモーションモジュール(パラパラ動画の連続フレーム生成)


class SourceKind(StrEnum):
    """ダウンロード元の種類。"""

    huggingface = "huggingface"
    url = "url"


class ModelFile(BaseModel):
    """モデルを構成する1ファイルのダウンロード定義。"""

    source: SourceKind
    # data_dir/models 配下の相対サブディレクトリ(例: "checkpoints", "vae")
    dest_subdir: str
    # 保存ファイル名(ComfyUIから参照される名前)
    filename: str
    # source=huggingface のとき: リポジトリIDと(任意の)リビジョン
    repo: str | None = None
    # HFリポジトリ内のパス(サブフォルダ含む)。未指定なら filename を使う。
    # 例: "split_files/vae/wan2.2_vae.safetensors" を取得して filename へ正規化保存する。
    repo_path: str | None = None
    revision: str | None = None
    # source=url のとき: 直接ダウンロードURL
    url: str | None = None
    # 整合性検証用(判明している場合のみ)
    sha256: str | None = None
    # 概算サイズ(MB)。ディスク見積り・進捗表示に使用
    size_mb: int = 0
    # ダウンロード後に展開が必要なアーカイブ(zip等)か
    extract: bool = False


class ModelEntry(BaseModel):
    """カタログ上の1モデル。"""

    id: str
    name: str
    type: ModelType
    family: str  # 例: SDXL / FLUX.1 / FLUX.2 / Qwen / Wan / LTX / ESRGAN
    description: str
    license: str
    commercial_use: bool
    # 動作に必要な目安VRAM(MiB)。実機VRAMとの比較で適合判定に使う(0=ほぼ不問)
    vram_min_mib: int
    quant: str | None = None  # 例: fp8 / gguf-q4 / nf4 / int4
    recommended: bool = False
    # repo/filename 等のメタ情報が検証済みか(未検証はUIで注意表示)
    verified: bool = False
    files: list[ModelFile]
